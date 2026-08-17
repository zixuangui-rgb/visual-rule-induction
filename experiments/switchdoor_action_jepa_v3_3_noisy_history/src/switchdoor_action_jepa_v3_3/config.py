from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-3-noisy-cross-level-belief"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
STATUSES = ("CONTINUE", "WIN")
TARGET_COLORS = ("green", "blue")
PROBE_ORDERS = ("green_first", "blue_first")
CONDITION_IDS = (
    "correct",
    "uniform",
    "opposite",
    "same_color_donor",
    "reset",
    "evidence_masked",
    "win_gated",
    "win_only",
    "oracle",
    "oracle_opposite",
)
SUCCESSOR_MODES = ("predicted", "real")
TRAINING_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)


class ContractError(ValueError):
    """A scientific contract, identity, or fixed-denominator check failed."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _validate_predecessors(data: Mapping[str, Any]) -> None:
    recipes = data.get("predecessor_exclusions")
    expected = (
        (
            "switchdoor-action-jepa-v3-history-goal",
            {"train": 2026081311, "selection": 2026081312, "confirmation": 2026081313},
            "4445b8fdf6428d19c8ecd93b83fc48296e6834525e1fe8b6cec6f0b6d192e16c",
        ),
        (
            "switchdoor-action-jepa-v3-1-paired-history",
            {"train": 2026081411, "selection": 2026081412, "confirmation": 2026081413},
            "59b9aa4a83c1871a87d3fc7a4383022f8b858f6381c6bc7f598a5c1cbf62d066",
        ),
        (
            "switchdoor-action-jepa-v3-2-explicit-belief",
            {"train": 2026081511, "selection": 2026081512, "confirmation": 2026081513},
            "47c552c3e134b58b8070158295f1169316a4aa7997199d21757e87261aead762",
        ),
    )
    _require(
        isinstance(recipes, list) and len(recipes) == len(expected), "three exclusions required"
    )
    for index, (recipe, registered) in enumerate(zip(recipes, expected, strict=True)):
        protocol, seeds, digest = registered
        _require(
            recipe.get("protocol_id") == protocol
            and recipe.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128}
            and recipe.get("generation_seeds") == seeds
            and recipe.get("levels_per_game") == 3
            and recipe.get("oracle_action_range") == [8, 24]
            and recipe.get("maximum_extra_walls") == 3
            and recipe.get("expected_d4_orbit_count") == 864
            and recipe.get("d4_orbit_set_sha256") == digest,
            f"predecessor exclusion {index} changed",
        )
    _require(
        data.get("expected_predecessor_union_d4_orbit_count") == 2592,
        "predecessor union size changed",
    )


def _validate_post_registration_non_overlap(data: Mapping[str, Any]) -> None:
    registered = data.get("post_registration_non_overlap", {})
    _require(registered.get("immutable_current_bank") is True, "V3.3 bank must remain fixed")
    _require(
        registered.get("replay_order")
        == [
            PROTOCOL_ID,
            "switchdoor-action-jepa-v3-2-1-reader-qualification",
            "switchdoor-action-jepa-v3-2-2-cycle-aware-controller",
        ],
        "post-registration replay order changed",
    )
    expected = (
        (
            "switchdoor-action-jepa-v3-2-1-reader-qualification",
            "2e52ef69e6d23aa028169ef12d2e7ec56a86c8a554bb7bb72923c3f5d528b87b",
            {
                "root_counts": {"train": 512, "selection": 128, "confirmation": 128},
                "generation_seeds": {
                    "train": 2026081711,
                    "selection": 2026081712,
                    "confirmation": 2026081713,
                },
                "levels_per_game": 2,
                "oracle_action_range": [8, 24],
                "maximum_extra_walls": 3,
            },
            1536,
            "d08d268b2614a80456725694caf0ada0d7d9d44317fbe821d2ca49f83dd10ad4",
        ),
        (
            "switchdoor-action-jepa-v3-2-2-cycle-aware-controller",
            "2d060fd1ea1c731d22d83d07c9b531b067c2e26fb5be7d7a15e30cf45316d8e1",
            {
                "split": "confirmation",
                "root_count": 128,
                "generation_seed": 2026081821,
                "levels_per_game": 2,
                "oracle_action_range": [8, 24],
                "maximum_extra_walls": 3,
            },
            256,
            "49eea138a4740d58baaf4ae6bf4387c48439a8ae589f6f1feb2f0cd285a1c0c3",
        ),
    )
    later = registered.get("later_protocols")
    _require(isinstance(later, list) and len(later) == 2, "two later protocols required")
    for index, (entry, wanted) in enumerate(zip(later, expected, strict=True)):
        protocol_id, config_sha, recipe, count, orbit_sha = wanted
        _require(
            entry.get("protocol_id") == protocol_id
            and entry.get("source_scientific_config_sha256") == config_sha
            and entry.get("replay_recipe") == recipe
            and entry.get("expected_d4_orbit_count") == count
            and entry.get("d4_orbit_set_sha256") == orbit_sha,
            f"later-protocol replay recipe {index} changed",
        )
    _require(
        registered.get("expected_later_union_d4_orbit_count") == 1792
        and registered.get("expected_later_union_d4_orbit_set_sha256")
        == "1ac7c4bb76bc7597cc52a90e331856763072058aec508937102af412b4c37715"
        and registered.get("expected_old_and_later_union_d4_orbit_count") == 4384
        and registered.get("expected_old_and_later_union_d4_orbit_set_sha256")
        == "e7f477eae1ca049238a7df99d3a2a7f4c2f61c8a48d7f356c8e594459169a108"
        and registered.get("expected_pairwise_d4_overlap") == 0,
        "post-registration union commitment changed",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the single machine-readable scientific contract."""

    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported config schema")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")
    _require(value.get("protocol_revision") == 2, "V3.3 revision 2 is required")

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "registered task is 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "action order changed")
    _require(tuple(task.get("statuses", ())) == STATUSES, "status order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 2, "V3.3 uses exactly L1 and L2")
    resolution = task.get("render_resolution")
    _require(resolution == 448, "registered render_resolution changed")

    data = value.get("data", {})
    _require(
        data.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128},
        "registered root counts changed",
    )
    _require(
        data.get("generation_seeds")
        == {"train": 2026081611, "selection": 2026081612, "confirmation": 2026081613},
        "registered generation seeds changed",
    )
    _require(data.get("oracle_action_range") == [8, 24], "oracle action range changed")
    _require(data.get("maximum_extra_walls") == 3, "extra-wall generator changed")
    _require(data.get("split_unit") == "base_game_root", "split unit changed")
    _require(data.get("independent_unit") == "base_game_root", "independent unit changed")
    _require(data.get("d4_equivalent_layouts_share_a_split") is True, "D4 isolation required")
    _require(tuple(data.get("probe_orders", ())) == PROBE_ORDERS, "probe orders changed")
    _require(data.get("l1_probe_policy", {}).get("target_blind") is True, "L1 must be target blind")
    _require(data.get("l1_noise_blocks") == 2, "L1 neutral prefix changed")
    _require(data.get("neutral_block_events") == 3, "neutral block length changed")
    _require(
        data.get("history_delays")
        == {
            "train": [0, 3, 6, 12],
            "selection": [0, 3, 6, 12],
            "confirmation": [0, 6, 12, 24],
        },
        "registered delay grid changed",
    )
    _require(data.get("formal_confirmation_delay") == 24, "formal OOD delay changed")
    _require(data.get("max_history_events") == 96, "maximum history length changed")
    _require(
        data.get("history_rows_per_root") == {"train": 16, "selection": 16, "confirmation": 16},
        "history rows per root changed",
    )
    _require(data.get("expected_current_d4_orbit_count") == 576, "current orbit count changed")
    _require(
        data.get("current_d4_orbit_set_sha256")
        == "afc143f26ab57ae3673ddb94e25d229109db9e2289add2658039f1cff6af6984",
        "current V3.3 orbit commitment changed",
    )
    _validate_predecessors(data)
    _validate_post_registration_non_overlap(data)

    canonical_encoder = {
        "model_id": "facebookresearch/vjepa2_1_vit_base_384",
        "architecture": "ViT-B/16",
        "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
        "checkpoint_key": "ema_encoder",
        "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
        "model_input_size": 384,
        "native_patch_grid": [24, 24],
        "pool_grid": [7, 7],
        "output_shape": [49, 768],
        "frozen": True,
    }
    encoder = value.get("encoder", {})
    _require(
        all(encoder.get(key) == expected for key, expected in canonical_encoder.items()),
        "canonical frozen V-JEPA feature contract changed",
    )

    model = value.get("history_model", {})
    _require(model.get("successor_feature_dim") == 2, "T7 logit dimension changed")
    _require(
        model.get("reader_logits_order") == ["green", "blue"],
        "T7 logit order changed",
    )
    _require(
        {
            key: model.get(key)
            for key in ("action_embedding_dim", "status_embedding_dim", "event_dim", "memory_dim")
        }
        == {
            "action_embedding_dim": 32,
            "status_embedding_dim": 16,
            "event_dim": 128,
            "memory_dim": 128,
        },
        "registered history model dimensions changed",
    )
    _require(model.get("gru_layers") == 1 and model.get("dropout") == 0.0, "GRU changed")
    _require(model.get("belief_output") == ["p_green", "p_blue"], "belief order changed")
    evidence_masking = model.get("evidence_masking", {})
    _require(
        evidence_masking.get("training_mask_is_all_false") is True
        and evidence_masking.get("neutralization") == "per_event_common_mode"
        and evidence_masking.get("formula")
        == "for each masked event with logits [g,b], set m=(g+b)/2 and replace [g,b] with [m,m]"
        and evidence_masking.get("removed_information")
        == "the directional green-minus-blue logit difference"
        and evidence_masking.get("preserved_information")
        == "that event's common-mode logit mean or offset"
        and evidence_masking.get("preserved_fields")
        == ["action identity", "factual status", "event order", "valid sequence length"],
        "common-mode evidence mask changed",
    )
    win_gating = model.get("win_gating", {})
    _require(
        win_gating.get("neutralization") == "per_event_common_mode"
        and win_gating.get("formula")
        == "for each non-WIN event with logits [g,b], set m=(g+b)/2 and replace [g,b] with [m,m]"
        and win_gating.get("preserved_fields")
        == [
            "all event action identities",
            "all factual statuses",
            "event order",
            "valid sequence length",
        ],
        "win_gated diagnostic changed",
    )
    _require(model.get("query_context_update") == "none", "query history updates are excluded")

    bindings = value.get("source_bindings", {})
    reader = bindings.get("reader_v3_2_1", {})
    _require(
        reader.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-1-reader-qualification"
        and reader.get("source_scientific_config_sha256")
        == "2e52ef69e6d23aa028169ef12d2e7ec56a86c8a554bb7bb72923c3f5d528b87b"
        and reader.get("required_selection_winner") == "t7_repaired"
        and reader.get("reader_checkpoint_relative_template") == "t7_repaired/seed_{seed}.pt"
        and reader.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-1-v1"
        and reader.get("qualification_source")
        == "V3.2.2 confirmation report only; it already binds the selected V3.2.1 reader and its qualification, and V3.3 rebinds every reported model identity to the supplied artifact files"
        and reader.get("allowed_output") == "exactly two frozen logits ordered green, blue"
        and reader.get("seed_mapping") == "identity"
        and reader.get("frozen") is True
        and reader.get("reselection") is False,
        "V3.2.1 T7 binding changed",
    )
    controller = bindings.get("controller_v3_2", {})
    _require(
        controller.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-explicit-belief"
        and controller.get("source_scientific_config_sha256")
        == "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"
        and controller.get("checkpoint_relative_template") == "seed_{seed}.pt"
        and controller.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-v1"
        and controller.get("loaded_components")
        == ["predictor", "dual_value", "residual_scale", "encoder_identity"]
        and controller.get("excluded_component")
        == (
            "legacy belief_head is never instantiated or used for inference; "
            "its checkpoint state is hashed only to rebind V3.2.2 provenance"
        )
        and controller.get("seed_mapping") == "identity"
        and controller.get("frozen") is True,
        "V3.2 controller binding changed",
    )
    qualification_source = bindings.get("qualification_v3_2_2", {})
    _require(
        qualification_source.get("source_protocol_id")
        == "switchdoor-action-jepa-v3-2-2-cycle-aware-controller"
        and qualification_source.get("source_scientific_config_sha256")
        == "2d060fd1ea1c731d22d83d07c9b531b067c2e26fb5be7d7a15e30cf45316d8e1"
        and qualification_source.get("required_report") == "confirmation_report"
        and qualification_source.get("required_qualified") is True
        and qualification_source.get("required_status")
        == "cycle_aware_controller_qualified_for_v3_3"
        and qualification_source.get("required_winner_reader") == "t7_repaired"
        and qualification_source.get("required_controller") == "cycle_aware"
        and qualification_source.get("required_model_receipts_per_seed")
        == ["reader", "controller_v3_2"],
        "V3.2.2 qualification binding changed",
    )
    _require(
        bindings.get("parameter_updates") == "history_model only during offline training"
        and bindings.get("test_time_parameter_updates") is False,
        "source freeze contract changed",
    )

    training = value.get("training", {})
    _require(tuple(training.get("seeds", ())) == TRAINING_SEEDS, "training seed grid changed")
    _require(
        training.get("history_checkpoint_schema") == "switchdoor-action-jepa-v3-3-v2",
        "V3.3 checkpoint schema changed",
    )
    history = training.get("history", {})
    _require(
        history.get("optimizer") == "AdamW"
        and history.get("epochs") == 20
        and history.get("batch_size") == 16
        and history.get("learning_rate") == 3e-4
        and history.get("weight_decay") == 1e-4
        and history.get("gradient_clip") == 1.0
        and history.get("loss") == "balanced_cross_entropy"
        and history.get("input_condition") == "correct"
        and history.get("target")
        == "trainer-private target-color class derived from the factual L1 outcome"
        and history.get("strata") == ["target_color", "probe_order", "delay_events"]
        and history.get("stratum_count") == 16
        and history.get("samples_per_stratum_per_full_batch") == 1
        and history.get("sampling")
        == (
            "shuffle each stratum independently without replacement within each epoch; "
            "every full batch draws one row from each of the 16 strata, so every epoch "
            "covers all 128 rows in every stratum exactly once"
        )
        and history.get("sampling_replacement_within_epoch") is False
        and history.get("steps_per_epoch") == 128,
        "history training budget or sampling changed",
    )
    _require(
        training.get("trainable_modules")
        == [
            "history_model.action",
            "history_model.status",
            "history_model.event",
            "history_model.history",
            "history_model.output",
        ],
        "trainable module list changed",
    )
    _require(training.get("choose_best_seed_epoch_or_checkpoint") is False, "selection forbidden")

    evaluation = value.get("evaluation", {})
    _require(tuple(evaluation.get("conditions", ())) == CONDITION_IDS, "conditions changed")
    condition_definitions = evaluation.get("condition_definitions", {})
    _require(
        condition_definitions.get("win_only")
        == "bypass HistoryBeliefHead, softmax the frozen T7 reader's two logits from the correct L1 factual WIN successor into [p_green,p_blue], then pass that probability belief to the controller; diagnostic only",
        "win_only probability interface changed",
    )
    _require(tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "modes changed")
    _require(
        evaluation.get("formal_condition") == "correct"
        and evaluation.get("qualification_split") == "confirmation"
        and evaluation.get("non_qualification_split_role")
        == "train and selection metrics are descriptive only and cannot satisfy or replace a fresh T7 positive control, oracle downstream positive control, history gate or leave-one-seed-out gate"
        and evaluation.get("formal_successor_mode") == "predicted"
        and evaluation.get("formal_delay_events") == 24
        and evaluation.get("primary_level") == 2,
        "formal evaluation cell changed",
    )
    _require(
        {
            key: evaluation.get(key)
            for key in (
                "primary_metric",
                "main_comparison",
                "donor_comparison",
                "opposite_directional_flip",
                "oracle_directional_flip_ceiling",
                "oracle_headroom",
                "bootstrap_unit",
                "bootstrap_estimand",
                "donor_bootstrap_unit",
            )
        }
        == {
            "primary_metric": (
                "L2 efficiency = success * (oracle_steps_from_common_query / "
                "actual_steps_from_common_query)^2"
            ),
            "main_comparison": (
                "within the same checkpoint, root, target twin, probe order and query, "
                "correct minus uniform L2 efficiency at the formal delay under predicted "
                "successors"
            ),
            "donor_comparison": (
                "within the same checkpoint and query, same_color_donor minus uniform L2 "
                "efficiency at the formal delay under predicted successors"
            ),
            "opposite_directional_flip": (
                "with query and L2 prefix fixed, correct history first reaches the query "
                "target and opposite history first reaches the opposite visible target; "
                "either run reaching no target makes the paired indicator zero"
            ),
            "oracle_directional_flip_ceiling": (
                "with query and L2 prefix fixed, oracle first reaches the query target and "
                "oracle_opposite first reaches the opposite visible target; either run "
                "reaching no target makes the paired indicator zero"
            ),
            "oracle_headroom": (
                "under cycle_aware predicted successors, mean oracle efficiency minus mean "
                "uniform efficiency"
            ),
            "bootstrap_unit": "base_game_root",
            "bootstrap_estimand": (
                "paired condition effect averaged within each root over both target twins, "
                "both probe orders and all five registered seeds"
            ),
            "donor_bootstrap_unit": "non_overlapping_sorted_root_dyad",
        },
        "registered estimands or statistical units changed",
    )
    _require(
        evaluation.get("action_cap_oracle_factor") == 3.0,
        "registered action cap factor changed",
    )
    _require(evaluation.get("controller") == "cycle_aware", "cycle-aware controller required")
    _require(
        evaluation.get("controller_definition")
        == {
            "state_identity": "exact frame ID of the current real RGB",
            "per_state_memory": "execution count for each registered action",
            "selection": "restrict to actions with the minimum execution count at the current frame ID, then select the highest action score",
            "score_tie_break": "first action in registered action order",
            "count_update": "increment only the action actually executed in the real environment, after selection",
            "predicted_event_writes": False,
            "reset": "empty memory at the start of every episode, condition and successor mode",
            "learned_parameters_or_hyperparameters": False,
        },
        "exact V3.2.2 cycle-aware selector changed",
    )
    _require(
        evaluation.get("bootstrap_resamples") == 5000
        and evaluation.get("bootstrap_seed") == 2026081691,
        "registered bootstrap recipe changed",
    )
    _require(
        evaluation.get("bootstrap_method") == "percentile"
        and evaluation.get("bootstrap_quantiles") == [0.025, 0.975],
        "bootstrap interval definition changed",
    )
    positive_controls = evaluation.get("positive_controls", {})
    _require(
        positive_controls
        == {
            "fresh_t7_win": (
                "on confirmation only, root-bootstrap CI95 lower bound of "
                "twin_both_correct is greater than 0.5, and all five leave-one-seed-out "
                "point estimates are greater than 0.5"
            ),
            "oracle_headroom": (
                "on confirmation only, root-bootstrap CI95 lower bound under cycle_aware "
                "predicted successors is greater than 0"
            ),
            "oracle_directional_flip_ceiling": (
                "on confirmation only, root-bootstrap CI95 lower bound under cycle_aware "
                "predicted successors is greater than 0.5"
            ),
            "requires_all": True,
        },
        "all fresh positive controls are required",
    )
    qualification = evaluation.get("qualification", {})
    _require(
        qualification
        == {
            "efficiency": (
                "on confirmation only, paired root-bootstrap CI95 lower bound of correct "
                "minus uniform L2 efficiency at the formal delay under predicted successors "
                "is greater than zero"
            ),
            "mechanism": (
                "on confirmation only, paired root-bootstrap CI95 lower bound of "
                "opposite-history directional flip rate at the formal delay under predicted "
                "successors exceeds 0.5"
            ),
            "cross_layout": (
                "on confirmation only, paired root-dyad-bootstrap CI95 lower bound of "
                "same_color_donor minus uniform L2 efficiency at the formal delay under "
                "predicted successors is greater than zero"
            ),
            "evidence_content": (
                "on confirmation only, paired root-bootstrap CI95 lower bound of correct "
                "minus length-preserving common-mode evidence_masked L2 efficiency at the "
                "formal delay under predicted successors is greater than zero"
            ),
            "leave_one_seed_out": (
                "on confirmation only, remove each registered seed in turn and recompute all "
                "four history-gate point estimates; every omission must remain on the "
                "qualifying side of its registered threshold"
            ),
            "requires_all": True,
        },
        "all four history gates and leave-one-seed-out gate are required",
    )
    _require(
        evaluation.get("status_values")
        == [
            "source_not_qualified",
            "fresh_reader_no_go",
            "downstream_positive_control_no_go",
            "history_not_qualified",
            "history_qualified_for_v4",
        ],
        "registered status vocabulary changed",
    )
    _require(
        evaluation.get("status_rule")
        == (
            "source_not_qualified if any upstream receipt, status or artifact identity "
            "fails; otherwise fresh_reader_no_go if fresh_t7_win fails; otherwise "
            "downstream_positive_control_no_go if either oracle positive control fails; "
            "otherwise history_not_qualified if any four history gate or any history "
            "leave-one-seed-out point gate fails; otherwise history_qualified_for_v4"
        ),
        "registered status priority changed",
    )
    _require(
        evaluation.get("real_successor_conditions")
        == ["correct", "win_gated", "win_only", "oracle", "oracle_opposite"]
        and evaluation.get("belief_delay_curve_conditions")
        == [
            "correct",
            "opposite",
            "same_color_donor",
            "reset",
            "evidence_masked",
            "win_gated",
        ],
        "diagnostic condition coverage changed",
    )
    _require(
        evaluation.get("donor_bootstrap_unit") == "non_overlapping_sorted_root_dyad",
        "donor bootstrap unit changed",
    )
    _require(
        evaluation.get("test_time_parameter_updates") is False
        and evaluation.get("query_events_update_belief") is False
        and evaluation.get("predicted_events_update_belief") is False
        and evaluation.get("registered_l2_prefix_excluded_from_actual_steps") is True
        and evaluation.get("all_registered_episodes_remain_in_denominator") is True
        and evaluation.get("confirmation_is_fresh") is True,
        "frozen confirmation contract changed",
    )
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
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
