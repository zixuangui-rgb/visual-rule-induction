from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v4-metaexploration"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
STATUSES = ("CONTINUE", "WIN")
TARGET_COLORS = ("green", "blue")
COMPOSITION_CELLS = ("C-ID", "C-Compose")
VIEWS = ("canonical",)
INTENTS = ("GO_GREEN", "GO_BLUE")
BELIEF_CLASSES = ("green", "blue", "unknown")
EVENT_CLASSES = (
    "move",
    "blocked_move",
    "no_effect_interact",
    "button_opened_door",
    "wrong_goal_continue",
    "correct_goal_win",
)
CONDITION_IDS = (
    "random",
    "nearest",
    "count_novelty",
    "try_both",
    "carry_all",
    "context_blind",
    "memoryless_public_state",
    "no_predictor",
    "level_reset",
    "same_target_donor",
    "history_masked",
    "opposite_history",
    "bayes_teacher",
    "oracle_intent",
    "oracle_opposite_intent",
    "clairvoyant_oracle",
)
SUCCESSOR_MODES = ("predicted", "real")
TRAINING_SEEDS = (2026081931, 2026081932, 2026081933, 2026081934, 2026081935)


class ContractError(ValueError):
    """A registered scientific contract or identity check failed."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ContractError(f"duplicate JSON key in scientific config: {key}")
        value[key] = item
    return value


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-finite JSON constant in scientific config: {token}")


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def source_seed_for(config: Mapping[str, Any], training_seed: int) -> int:
    mapping = config["source_bindings"]["v3_3"]["v4_seed_to_source_seed"]
    try:
        return int(mapping[str(training_seed)])
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError(f"unregistered V4 training seed: {training_seed}") from error


def root_count(config: Mapping[str, Any], split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return int(config["data"]["splits"][split]["root_count"])


def _validate_task(config: Mapping[str, Any]) -> None:
    task = config.get("task", {})
    _require(task.get("grid_size") == 7, "V4 task must use the registered 7x7 grid")
    _require(task.get("render_resolution") == 448, "render resolution changed")
    _require(tuple(task.get("actions", ())) == ACTIONS, "primitive action order changed")
    _require(tuple(task.get("statuses", ())) == STATUSES, "status order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_root") == 5, "V4 requires exactly five levels")
    _require(task.get("fixed_target_across_levels") is True, "target bit must persist")
    _require(task.get("fixed_context_motif_across_levels") is True, "context must persist")
    _require(
        task.get("objects_per_level") == {"buttons": 1, "doors": 1, "visible_targets": 2},
        "V4 object inventory changed",
    )
    _require(
        task.get("physical_rule")
        == "INTERACT once while standing on the single button opens the single door permanently",
        "registered physical rule changed",
    )
    _require(
        task.get("wrong_goal_status") == "CONTINUE"
        and task.get("correct_goal_status") == "WIN"
        and task.get("win_advances_to_next_level") is True,
        "goal feedback contract changed",
    )
    _require(
        task.get("instructions_rules_and_goal_text_visible") is False,
        "rules or goal text must remain hidden",
    )
    _require(
        task.get("model_visible")
        == [
            "ordered real RGB observations through the frozen source feature interface",
            (
                "a real LEVEL_START observation of each level's initial RGB before the first "
                "intent, encoded with NO_ACTION"
            ),
            (
                "the real primitive action and factual CONTINUE or WIN status after each "
                "executed action"
            ),
            "level boundaries, valid history length and registered public visit or cycle counts",
            (
                "two target-intent candidate feature vectors derived from frozen source "
                "predictions and public controller state"
            ),
        ]
        and task.get("model_hidden")
        == [
            "the game-private target bit",
            "rule, goal or success-condition text",
            "symbolic coordinates, oracle paths or oracle distances",
            "teacher posterior, teacher Q values or trainer-private event labels at inference",
            "root, split, composition cell, visual-view, twin or condition identity",
        ],
        "registered model information boundary changed",
    )


def _validate_data(config: Mapping[str, Any]) -> None:
    data = config.get("data", {})
    splits = data.get("splits", {})
    expected = {
        "train": (4096, 2026081911, {"C-ID": 4096, "C-Compose": 0}),
        "selection": (512, 2026081912, {"C-ID": 242, "C-Compose": 270}),
        "confirmation": (512, 2026081913, {"C-ID": 242, "C-Compose": 270}),
    }
    _require(tuple(splits) == SPLITS, "split order or identity changed")
    for split, (count, seed, cells) in expected.items():
        entry = splits.get(split, {})
        _require(
            entry.get("root_count") == count
            and entry.get("generation_seed") == seed
            and entry.get("composition_cells") == cells,
            f"registered {split} split changed",
        )
        _require(sum(cells.values()) == count, f"{split} cell counts do not sum to roots")
    _require(
        data.get("split_unit") == "complete_five_level_root"
        and data.get("independent_unit") == "complete_five_level_root",
        "complete five-level root must remain the split and analysis unit",
    )
    _require(tuple(data.get("target_twins", ())) == TARGET_COLORS, "target twins changed")
    _require(
        data.get("all_five_levels_and_twins_share_split") is True
        and data.get("d4_equivalent_layouts_share_split") is True,
        "root-family leakage controls changed",
    )
    _require(
        data.get("oracle_action_range_per_level") == [8, 24]
        and data.get("maximum_extra_walls") == 3,
        "registered layout difficulty recipe changed",
    )
    factors = data.get("composition_factors", {})
    _require(
        factors.get("order") == ["topology", "probe_cost_direction", "button_position"],
        "composition factor order changed",
    )
    _require(
        factors.get("topology") == ["straight_h", "straight_v", "zigzag_h", "zigzag_v"]
        and factors.get("probe_cost_direction") == ["green_cheaper", "blue_cheaper", "symmetric"]
        and factors.get("button_position") == ["near_start", "off_axis", "near_door"],
        "composition factor levels changed",
    )
    _require(
        factors.get("C-ID") == "triples whose three registered indices sum to an even integer"
        and factors.get("C-Compose")
        == "triples whose three registered indices sum to an odd integer",
        "composition holdout rule changed",
    )
    _require(
        factors.get("root_assignment")
        == (
            "assign one registered factor triple to each complete root; all five fresh level "
            "layouts in that root satisfy the same triple and therefore the root belongs to "
            "exactly one composition cell"
        ),
        "root-level composition assignment changed",
    )
    _require(
        set(factors.get("probe_cost_direction_semantics", {}))
        == {
            "independence",
            "green_cheaper",
            "blue_cheaper",
            "symmetric",
        },
        "probe-cost-direction semantics changed",
    )
    feasibility = factors.get("context_independent_feasibility_filter", {})
    _require(
        feasibility.get("scope") == "every non-symmetric geometry before motif assignment"
        and feasibility.get("motif_independent") is True,
        "context-independent feasibility filter changed",
    )
    _require("visual_swap" not in data, "visual-swap is not a registered V4 data view")
    context = data.get("context_prior", {})
    _require(
        context.get("location") == "palette-neutral motif drawn inside the single button"
        and context.get("motifs")
        == {
            "double_bar": {"p_green": 0.75},
            "single_dot": {"p_green": 0.5},
            "hollow_ring": {"p_green": 0.25},
        }
        and context.get("allocation_unit") == "split and exact composition factor triple"
        and context.get("randomization_independence")
        == (
            "Use a domain-separated deterministic motif schedule that is never consumed or "
            "shifted by layout proposal, rejection or resampling; accept every layout using a "
            "context-neutral placeholder before attaching its scheduled motif."
        )
        and context.get("formal_c_compose_allocation")
        == {
            "roots_per_exact_triple": 15,
            "roots_per_motif_per_exact_triple": 5,
            "exact_motif_balance": True,
        }
        and context.get("physical_effect") == "none"
        and context.get("same_motif_for_all_five_levels_and_both_target_twins") is True,
        "context-conditioned target prior changed",
    )
    independence = data.get("context_geometry_independence_audit", {})
    _require(
        independence.get("masked_motif_stratum") == "split and exact composition factor triple"
        and "0.25/n" in independence.get("finite_remainder_bound", "")
        and independence.get("surface_baseline", {}).get("role")
        == "descriptive shortcut diagnostic, never eligible for baseline selection or a qualification claim"
        and independence.get("surface_baseline", {}).get("formal_expectation")
        == (
            "Every formal C-Compose stratum has mean_p_green=0.5 and optimistic accuracy=0.5 "
            "exactly."
        ),
        "context-geometry independence audit changed",
    )


def _validate_source(config: Mapping[str, Any]) -> None:
    source = config.get("source_bindings", {}).get("v3_3", {})
    _require(
        source.get("source_protocol_id") == "switchdoor-action-jepa-v3-3-noisy-cross-level-belief"
        and source.get("source_scientific_config_sha256")
        == "c13c622ad2e0b18b7df19bba9bae1c5ebef9445775b61626729b39942a572cd5"
        and source.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-3-v2",
        "V3.3 scientific source binding changed",
    )
    expected_source_seeds = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)
    _require(
        tuple(source.get("source_seeds", ())) == expected_source_seeds, "source seed grid changed"
    )
    _require(
        tuple(source_seed_for(config, seed) for seed in TRAINING_SEEDS) == expected_source_seeds,
        "V4-to-V3.3 seed mapping changed",
    )
    qualification = source.get("qualification_report", {})
    _require(
        qualification.get("required_status") == "history_qualified_for_v4"
        and qualification.get("required_qualified") is True
        and qualification.get("must_recompute_all_v3_3_gates_from_raw_metrics") is True
        and qualification.get("must_rebind_every_seed_checkpoint") is True,
        "V3.3 qualification binding changed",
    )
    _require(
        source.get("required_frozen_state_hashes")
        == ["t7_reader", "predictor", "dual_value", "history_belief_head"]
        and source.get("all_source_parameters_frozen") is True
        and source.get("gradient_to_source") is False,
        "source freezing contract changed",
    )
    _require(
        config.get("source_bindings", {}).get("test_time_parameter_updates") is False,
        "test-time parameter updates are excluded",
    )


def _validate_interface_and_model(config: Mapping[str, Any]) -> None:
    interface = config.get("interface", {})
    _require(interface.get("intent_index") == {"GO_GREEN": 0, "GO_BLUE": 1}, "intent index changed")
    _require(
        interface.get("belief_index") == {"green": 0, "blue": 1, "unknown": 2},
        "belief index changed",
    )
    _require(tuple(interface.get("event_index", {})) == EVENT_CLASSES, "event class order changed")
    _require(
        interface.get("event_action_index")
        == {
            "MOVE_UP": 0,
            "MOVE_DOWN": 1,
            "MOVE_LEFT": 2,
            "MOVE_RIGHT": 3,
            "INTERACT": 4,
            "NO_ACTION": 5,
        },
        "event action index changed",
    )
    _require(
        interface.get("inputs")
        == {
            "real_event_features": "float[B,T,256]",
            "primitive_actions": "int64[B,T]",
            "factual_statuses": "int64[B,T]",
            "level_boundaries": "int64[B,T]",
            "event_supervision_mask": "bool[B,T]",
            "lengths": "int64[B]",
            "candidate_features": "float[B,T,2,8]",
        },
        "MetaExplorer input contract changed",
    )
    _require(
        interface.get("outputs")
        == {
            "event_logits": "float[B,T,6]",
            "belief_logits": "float[B,T,3]",
            "intent_q": "float[B,T,2]",
            "memory": "float[1,B,256]",
        },
        "MetaExplorer output contract changed",
    )
    _require(interface.get("candidate_feature_private_fields_forbidden") is True, "private leak")
    _require(
        interface.get("history_update")
        == "Only real executed events update MetaExplorer memory; predicted candidates never become facts.",
        "predicted events must not become facts",
    )
    model = config.get("metaexplorer", {})
    expected_dimensions = {
        "real_event_feature_dim": 256,
        "candidate_feature_dim": 8,
        "primitive_action_embedding_dim": 32,
        "status_embedding_dim": 8,
        "level_boundary_embedding_dim": 8,
        "intent_embedding_dim": 16,
        "event_dim": 192,
        "memory_dim": 256,
        "selector_hidden_dim": 256,
        "event_class_count": 6,
        "gru_layers": 1,
        "dropout": 0.1,
    }
    _require(
        all(model.get(key) == value for key, value in expected_dimensions.items()),
        "MetaExplorer architecture changed",
    )
    _require(tuple(model.get("belief_classes", ())) == BELIEF_CLASSES, "belief classes changed")
    _require(tuple(model.get("intent_classes", ())) == INTENTS, "intent classes changed")
    belief_semantics = model.get("belief_semantics", {})
    _require(
        belief_semantics.get("cold_start_before_any_real_observation") == [0.0, 0.0, 1.0]
        and belief_semantics.get("unknown_meaning")
        == (
            "no real observation has yet been processed; it is not entropy, confidence or an "
            "extra target hypothesis"
        ),
        "belief class semantics changed",
    )
    _require(
        model.get("checkpoint_schema") == "switchdoor-action-jepa-v4-metaexploration-v1",
        "V4 checkpoint schema changed",
    )


def _validate_teacher(config: Mapping[str, Any]) -> None:
    teacher = config.get("teacher", {})
    _require(
        teacher.get("type") == "exact public-state legal-graph try-first Bayes cost reference"
        and teacher.get("posterior_target")
        == "the exact target posterior implied only by public history"
        and teacher.get("q_target")
        == (
            "negative exact expected primitive-action cost of the legal-graph "
            "try-first-then-other reference policy for GO_GREEN and GO_BLUE under the public "
            "posterior; larger is better"
        )
        and teacher.get("tie_aware") is True
        and teacher.get("optimal_set_tolerance") == 1e-9
        and teacher.get("pre_evidence_twin_invariant") is True
        and teacher.get("teacher_labels_are_training_only") is True
        and teacher.get("clairvoyant_oracle_separate") is True,
        "public-history teacher contract changed",
    )


def _validate_training(config: Mapping[str, Any]) -> None:
    training = config.get("training", {})
    _require(tuple(training.get("seeds", ())) == TRAINING_SEEDS, "training seed grid changed")
    _require(
        training.get("optimizer") == "AdamW"
        and training.get("learning_rate") == 0.0003
        and training.get("learning_rate_schedule") == "constant"
        and training.get("warmup_updates") == 0
        and training.get("weight_decay") == 0.0001
        and training.get("gradient_clip") == 1.0
        and training.get("optimizer_state_continuous_across_all_stages_and_dagger_rounds") is True
        and training.get("root_batch_size") == 64
        and training.get("candidate_successor_mode") == "predicted"
        and training.get("real_event_source") == "executed real observations only",
        "registered optimizer recipe changed",
    )
    _require(
        training.get("loss_weights")
        == {
            "event_cross_entropy": 1.0,
            "belief_soft_cross_entropy": 1.0,
            "belief_brier": 0.25,
            "teacher_soft_q_kl": 1.0,
            "optimal_set_margin": 0.25,
            "pre_evidence_twin_symmetry": 0.5,
        }
        and training.get("teacher_soft_q_temperature") == 1.0
        and training.get("optimal_set_margin_value") == 0.1,
        "registered loss recipe changed",
    )
    stages = training.get("stages", {})
    pretrain = stages.get("event_belief_pretraining", {})
    imitation = stages.get("teacher_imitation", {})
    dagger = stages.get("dagger", {})
    trajectory_sources = [
        "bayes_teacher",
        "random",
        "nearest",
        "count_novelty",
        "try_both",
    ]
    _require(pretrain.get("optimizer_updates") == 8192, "event-belief budget changed")
    _require(
        imitation.get("optimizer_updates") == 8192
        and pretrain.get("trajectory_sources") == trajectory_sources
        and imitation.get("trajectory_sources") == trajectory_sources
        and pretrain.get("source_sampling")
        == imitation.get("source_sampling")
        == (
            "deterministic full-coverage root schedule: every 64 updates covers all 4096 "
            "roots once with 64 distinct roots per batch; each selected root contributes one "
            "of its 25 source-by-level groups plus both target twins; over 8192 updates every "
            "root appears exactly 128 times and every group appears 5 or 6 times"
        ),
        "static-stage trajectory coverage or teacher imitation budget changed",
    )
    _require(
        pretrain.get("targets")
        == [
            "trainer-private event class",
            "public-history teacher posterior",
            "pre-evidence twin symmetry",
        ]
        and imitation.get("targets")
        == [
            "both teacher intent Q values",
            "all tied optimal intents",
            "event class",
            "public-history teacher posterior",
            "pre-evidence twin symmetry",
        ],
        "static-stage supervision targets changed",
    )
    _require(
        dagger.get("rounds") == 8
        and dagger.get("rollout_roots_per_round") == 4096
        and dagger.get("target_twins_per_root") == 2
        and dagger.get("levels_per_rollout") == 5
        and dagger.get("level_progression")
        == (
            "run each root's green and blue target twins as a pair; retain both records for "
            "the current level, advance the pair only when both twins factually WIN within "
            "cap, and stop the pair after either twin times out or fails so unreachable later "
            "levels are never fabricated as student-reached states; each root therefore "
            "contributes one to five paired groups per round"
        )
        and dagger.get("optimizer_updates_per_round") == 2048
        and dagger.get("aggregate_all_previous_rounds") is True
        and dagger.get("aggregate_sampling")
        == (
            "root-balanced over the cumulative real student-reached aggregate: each round's "
            "2048 updates expose every root exactly 32 times, choose only among that root's "
            "actually reached round-and-level groups, keep both target twins together, and "
            "report multiplicity and level-reach coverage"
        )
        and dagger.get("ppo_or_policy_gradient") is False,
        "DAgger recipe changed",
    )
    _require(
        dagger.get("teacher_query")
        == "query the public-history Bayes teacher on every student-reached state",
        "DAgger teacher-query contract changed",
    )
    calculated = (
        int(pretrain["optimizer_updates"])
        + int(imitation["optimizer_updates"])
        + int(dagger["rounds"]) * int(dagger["optimizer_updates_per_round"])
    )
    _require(
        training.get("total_optimizer_updates_per_seed") == calculated == 32768,
        "total update budget is inconsistent",
    )
    _require(
        training.get("selection_can_choose_seed_epoch_or_checkpoint") is False
        and training.get("all_three_metaexplorer_modules_jointly_trainable") is True
        and training.get("test_time_parameter_updates") is False,
        "training or selection boundary changed",
    )


def _validate_evaluation(config: Mapping[str, Any]) -> None:
    evaluation = config.get("evaluation", {})
    _require(tuple(evaluation.get("conditions", ())) == CONDITION_IDS, "condition grid changed")
    _require(
        evaluation.get("condition_level_scope")
        == {
            "default": [1, 2, 3, 4, 5],
            "oracle_intent": [2],
            "oracle_opposite_intent": [2],
        },
        "condition-specific fixed denominator changed",
    )
    _require(
        evaluation.get("no_predictor_neutralized_candidate_indices") == [0, 1, 2, 3, 4],
        "no-predictor candidate intervention changed",
    )
    _require(
        tuple(evaluation.get("non_learning_baselines", ())) == CONDITION_IDS[:4],
        "baseline grid changed",
    )
    baseline = evaluation.get("baseline_selection", {})
    _require(
        baseline.get("split") == "selection"
        and baseline.get("cell") == "C-Compose"
        and baseline.get("view") == "canonical"
        and baseline.get("successor_mode") == "predicted"
        and baseline.get("metric") == "root_mean_l1_discovery_auc"
        and baseline.get("target_twin_aggregation")
        == "registered context-prior weights within root"
        and baseline.get("direction") == "maximize"
        and baseline.get("tie_order") == list(CONDITION_IDS[:4])
        and baseline.get("confirmation_reselection") is False,
        "baseline selection rule changed",
    )
    _require(
        tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "successor modes changed"
    )
    _require(
        evaluation.get("formal_successor_mode") == "predicted"
        and evaluation.get("formal_split") == "confirmation"
        and evaluation.get("formal_cell") == "C-Compose"
        and evaluation.get("formal_view") == "canonical",
        "formal evaluation panel changed",
    )
    _require(
        evaluation.get("evaluation_repetitions") == {"random": 8, "all_other_conditions": 1}
        and evaluation.get("random_repetition_seed") == 2026081961
        and evaluation.get("source_seed_grid_contract")
        == (
            "Every condition that executes the frozen Predictor, DualTargetValue or "
            "cycle-aware controller runs on the same five registered V4-training-seed to "
            "V3.3-source-seed pairs. Selection and confirmation comparisons pair on that "
            "seed identity before root aggregation; leave-one-seed-out removes the same pair "
            "from both sides. Only the exact clairvoyant path is source-independent."
        ),
        "evaluation repetitions changed",
    )
    panels = evaluation.get("registered_panels", {})
    _require(
        tuple(panels)
        == (
            "selection_baseline",
            "formal_confirmation",
            "real_next_localization",
            "c_id_diagnostic",
        ),
        "registered panel grid changed",
    )
    _require(
        panels["selection_baseline"].get("conditions") == list(CONDITION_IDS[:4])
        and panels["formal_confirmation"].get("conditions")
        == "all registered evaluation.conditions"
        and panels["real_next_localization"].get("conditions")
        == [
            "carry_all",
            "selected_non_learning_baseline",
            "context_blind",
            "level_reset",
            "same_target_donor",
            "opposite_history",
            "bayes_teacher",
            "clairvoyant_oracle",
        ]
        and panels["c_id_diagnostic"].get("conditions")
        == [
            "carry_all",
            "selected_non_learning_baseline",
            "context_blind",
            "level_reset",
            "same_target_donor",
            "opposite_history",
            "bayes_teacher",
            "clairvoyant_oracle",
        ]
        and panels["formal_confirmation"].get("cell") == "C-Compose"
        and panels["formal_confirmation"].get("view") == "canonical"
        and panels["formal_confirmation"].get("successor_mode") == "predicted"
        and evaluation.get("panel_execution_rule")
        == (
            "Run every row registered for each panel regardless of performance; do not "
            "materialize or interpret the unregistered Cartesian product of conditions, "
            "successor modes and cells."
        ),
        "formal panel execution contract changed",
    )
    action_budget = evaluation.get("action_budget", {})
    _require(
        action_budget.get("multiplier") == 3.0
        and action_budget.get("reference")
        == (
            "For each complete root, take the maximum across its five levels of the worst exact "
            "legal route that visits either target first and, after wrong-target CONTINUE, "
            "recovers and reaches the other target."
        )
        and action_budget.get("application")
        == (
            "Multiply the root reference by the registered multiplier and use that identical "
            "cap for all five levels, target twins, conditions and modes of the root."
        )
        and action_budget.get("same_cap_for_all_conditions") is True,
        "action budget changed",
    )
    _require(
        evaluation.get("fixed_denominator") is True
        and evaluation.get("failure_or_timeout_score") == 0.0
        and evaluation.get("all_registered_conditions_complete_despite_low_performance") is True
        and evaluation.get("confirmation_is_fresh") is True
        and evaluation.get("test_time_parameter_updates") is False,
        "fixed confirmation contract changed",
    )


def _validate_statistics_and_decision(config: Mapping[str, Any]) -> None:
    statistics = config.get("statistics", {})
    _require(
        statistics.get("independent_unit") == "complete_five_level_root"
        and statistics.get("paired_within_root") is True
        and statistics.get("bootstrap_method") == "paired stratified percentile root bootstrap"
        and statistics.get("bootstrap_resamples") == 10000
        and statistics.get("bootstrap_seed") == 2026081991
        and statistics.get("bootstrap_quantiles") == [0.025, 0.975]
        and statistics.get("leave_one_training_seed_out") is True,
        "registered root-level analysis changed",
    )
    _require(
        statistics.get("donor_bootstrap_unit")
        == "non_overlapping_root_dyad_within_composition_cell",
        "donor bootstrap unit changed",
    )
    _require(
        statistics.get("target_twin_aggregation")
        == (
            "within each root, weight green and blue twins by the registered context prior "
            "rather than averaging them equally"
        ),
        "target-twin weighting changed",
    )
    qualification = config.get("qualification", {})
    positive_controls = qualification.get("positive_controls", {})
    expected_positive_keys = {
        "source",
        "solvability",
        "pre_evidence_invariance",
        "derived_reversal_coverage",
        "teacher_headroom",
        "oracle_intent_directional_flip_ceiling",
        "oracle_intent_pair_routing_reach",
        "frozen_source",
        "requires_all",
    }
    expected_gate_keys = {
        "l1_exploration",
        "context_prior",
        "cross_level_carry",
        "opposite_direction",
        "cross_layout_history",
        "leave_one_seed_out",
        "requires_all",
    }
    _require(
        set(positive_controls) == expected_positive_keys
        and set(qualification.get("gates", {})) == expected_gate_keys,
        "mechanism positive controls changed",
    )
    threshold_values = {
        "l1_exploration": 0.0,
        "context_prior": 0.0,
        "cross_level_carry": 0.0,
        "cross_layout_history": 0.0,
        "opposite_direction": 0.5,
    }
    _require(
        qualification.get("thresholds")
        == {
            "comparison": "strictly_greater_than",
            "positive_control_ci_lower": {
                "teacher_headroom": 0.0,
                "oracle_intent_directional_flip_ceiling": 0.5,
                "oracle_intent_pair_routing_reach": 0.5,
            },
            "gate_ci_lower": threshold_values,
            "leave_one_seed_out_point": threshold_values,
        },
        "qualification thresholds changed",
    )
    _require(
        tuple(qualification.get("status_values", ()))
        == (
            "source_not_qualified",
            "exploration_assay_indeterminate",
            "metaexploration_not_qualified",
            "metaexploration_qualified_for_v5",
        ),
        "status values changed",
    )
    _require(
        positive_controls.get("requires_all") is True
        and qualification.get("gates", {}).get("requires_all") is True
        and qualification.get("only_formal_cell_can_qualify") == "C-Compose"
        and qualification.get("no_performance_based_early_stop") is True
        and qualification.get("no_post_confirmation_training_threshold_or_baseline_change") is True,
        "qualification decision rule changed",
    )
    claim = config.get("claim_boundary", {})
    _require(
        claim
        == {
            "positive_result": (
                "Within fixed SwitchDoor physics and a shared frozen low-level controller, "
                "the learned MetaExplorer amortizes a noisy visual context-conditioned "
                "task-family prior, uses real feedback to reduce first-level discovery cost "
                "on unseen factor combinations, and carries the acquired target belief across "
                "four fresh layouts."
            ),
            "does_not_establish": [
                "primitive-action-level open-ended autonomous exploration",
                "discovery of unseen physical rules or success semantics",
                "same-crossed, toggle, ordered-button or decoy mechanisms",
                "necessity of JEPA",
                (
                    "LLM reasoning, test-time weight learning, ARC-AGI-3 completion or "
                    "general intelligence"
                ),
            ],
            "excluded_from_v4": [
                "same-crossed mappings",
                "toggle dynamics",
                "button-order rules",
                "decoy buttons or doors",
                "LLM hypothesis proposal",
                "PPO or other policy-gradient training",
                "full-system or source-module unfreezing",
            ],
        },
        "registered claim boundary changed",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the single machine-readable scientific contract."""

    source = default_config_path() if path is None else Path(path)
    value = json.loads(
        source.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported config schema")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")
    _require(value.get("protocol_revision") == 1, "wrong protocol revision")
    _require(
        value.get("research_question")
        == (
            "Can an offline-trained and test-time-frozen MetaExplorer use a task-family prior "
            "plus only real public interaction history to reduce first-level discovery cost "
            "and transfer the discovered target belief across four fresh levels, relative to "
            "the strongest preregistered non-learning baseline?"
        ),
        "registered research question changed",
    )
    _validate_task(value)
    _validate_data(value)
    _validate_source(value)
    _validate_interface_and_model(value)
    _validate_teacher(value)
    _validate_training(value)
    _validate_evaluation(value)
    _validate_statistics_and_decision(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {path}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows
