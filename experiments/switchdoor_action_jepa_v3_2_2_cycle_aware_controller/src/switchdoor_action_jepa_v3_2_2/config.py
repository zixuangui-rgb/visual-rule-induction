from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-2-2-cycle-aware-controller"
SPLITS = ("confirmation",)
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGET_COLORS = ("green", "blue")
CONDITION_IDS = (
    "learned",
    "uniform",
    "opposite",
    "same_color_donor",
    "oracle",
    "oracle_opposite",
)
SUCCESSOR_MODES = ("predicted", "real")
CONTROLLER_IDS = ("greedy", "cycle_aware")
EVALUATION_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)


class ContractError(ValueError):
    """A registered scientific invariant failed."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _validate_predecessors(data: Mapping[str, Any]) -> None:
    expected = (
        (
            "switchdoor-action-jepa-v3-history-goal",
            {"train": 128, "selection": 32, "confirmation": 128},
            {"train": 2026081311, "selection": 2026081312, "confirmation": 2026081313},
            3,
            864,
            "4445b8fdf6428d19c8ecd93b83fc48296e6834525e1fe8b6cec6f0b6d192e16c",
        ),
        (
            "switchdoor-action-jepa-v3-1-paired-history",
            {"train": 128, "selection": 32, "confirmation": 128},
            {"train": 2026081411, "selection": 2026081412, "confirmation": 2026081413},
            3,
            864,
            "59b9aa4a83c1871a87d3fc7a4383022f8b858f6381c6bc7f598a5c1cbf62d066",
        ),
        (
            "switchdoor-action-jepa-v3-2-explicit-belief",
            {"train": 128, "selection": 32, "confirmation": 128},
            {"train": 2026081511, "selection": 2026081512, "confirmation": 2026081513},
            3,
            864,
            "47c552c3e134b58b8070158295f1169316a4aa7997199d21757e87261aead762",
        ),
        (
            "switchdoor-action-jepa-v3-3-noisy-cross-level-belief",
            {"train": 128, "selection": 32, "confirmation": 128},
            {"train": 2026081611, "selection": 2026081612, "confirmation": 2026081613},
            2,
            576,
            "afc143f26ab57ae3673ddb94e25d229109db9e2289add2658039f1cff6af6984",
        ),
        (
            "switchdoor-action-jepa-v3-2-1-reader-qualification",
            {"train": 512, "selection": 128, "confirmation": 128},
            {"train": 2026081711, "selection": 2026081712, "confirmation": 2026081713},
            2,
            1536,
            "d08d268b2614a80456725694caf0ada0d7d9d44317fbe821d2ca49f83dd10ad4",
        ),
    )
    recipes = data.get("predecessor_exclusions")
    _require(isinstance(recipes, list) and len(recipes) == 5, "five predecessor banks required")
    for index, (recipe, registered) in enumerate(zip(recipes, expected, strict=True)):
        protocol, roots, seeds, levels, count, digest = registered
        _require(
            recipe.get("protocol_id") == protocol
            and recipe.get("root_counts") == roots
            and recipe.get("generation_seeds") == seeds
            and recipe.get("levels_per_game") == levels
            and recipe.get("oracle_action_range") == [8, 24]
            and recipe.get("maximum_extra_walls") == 3
            and recipe.get("expected_d4_orbit_count") == count
            and recipe.get("d4_orbit_set_sha256") == digest,
            f"predecessor exclusion {index} changed",
        )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported schema_version")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "task must remain 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "action order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 2, "protocol requires exactly L1 and L2")
    _require(task.get("query_level_index") == 2, "query must remain L2")
    _require(task.get("render_resolution") == 448, "render resolution changed")
    _require(
        task.get("rule")
        == "INTERACT once while standing on the single button opens the single door permanently"
        and task.get("terminal")
        == "entering the game-private correct visible goal returns WIN; entering the other visible goal returns CONTINUE"
        and task.get("target_persistence")
        == "one hidden target-color bit is fixed across L1 and L2 of a game",
        "SwitchDoor dynamics or hidden-target contract changed",
    )

    data = value.get("data", {})
    _require(data.get("split") == "confirmation", "this package is confirmation-only")
    _require(data.get("root_count") == 128, "confirmation root denominator changed")
    _require(data.get("generation_seed") == 2026081821, "generation seed changed")
    _require(data.get("oracle_action_range") == [8, 24], "layout action range changed")
    _require(data.get("maximum_extra_walls") == 3, "layout wall recipe changed")
    _require(
        data.get("split_unit") == "base_game_root"
        and data.get("independent_unit") == "base_game_root",
        "root must remain the independent unit",
    )
    _require(data.get("belief_rows_per_root") == 2, "each root requires one twin pair")
    _require(data.get("d4_equivalent_layouts_share_a_split") is True, "D4 isolation required")
    _require(
        data.get("expected_predecessor_union_d4_orbit_count") == 4704
        and data.get("expected_predecessor_union_d4_orbit_set_sha256")
        == "da51f6c35ce643b6d324ecdf5b1592563109ad648342183fe2f85190263b890d"
        and data.get("expected_current_d4_orbit_count") == 256
        and data.get("current_d4_orbit_set_sha256")
        == "49eea138a4740d58baaf4ae6bf4387c48439a8ae589f6f1feb2f0cd285a1c0c3",
        "D4 bank commitments changed",
    )
    _validate_predecessors(data)

    encoder = value.get("encoder", {})
    expected_encoder = {
        "model_id": "facebookresearch/vjepa2_1_vit_base_384",
        "architecture": "ViT-B/16",
        "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
        "checkpoint_key": "ema_encoder",
        "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
        "model_input_size": 384,
        "pooled_patch_grid": [7, 7],
        "pooled_output_shape": [49, 768],
        "cache_dtype": "float16",
        "frozen": True,
    }
    _require(
        all(encoder.get(key) == expected for key, expected in expected_encoder.items()),
        "frozen V-JEPA feature contract changed",
    )

    bindings = value.get("source_bindings", {})
    reader = bindings.get("reader_v3_2_1", {})
    controller = bindings.get("controller_v3_2", {})
    _require(
        reader.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-1-reader-qualification"
        and reader.get("source_scientific_config_sha256")
        == "2e52ef69e6d23aa028169ef12d2e7ec56a86c8a554bb7bb72923c3f5d528b87b"
        and reader.get("required_selection_winner") == "t7_repaired"
        and reader.get("reader_checkpoint_relative_template") == "t7_repaired/seed_{seed}.pt"
        and reader.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-1-v1"
        and reader.get("required_receipts") == ["selection_receipt", "confirmation_report"]
        and reader.get("seed_mapping") == "identity"
        and reader.get("frozen") is True
        and reader.get("reselection") is False,
        "V3.2.1 reader binding changed",
    )
    _require(
        controller.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-explicit-belief"
        and controller.get("source_scientific_config_sha256")
        == "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"
        and controller.get("checkpoint_relative_template") == "seed_{seed}.pt"
        and controller.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-v1"
        and controller.get("loaded_components")
        == ["predictor", "dual_value", "residual_scale", "encoder_identity"]
        and controller.get("excluded_component") == "legacy belief_head"
        and controller.get("seed_mapping") == "identity"
        and controller.get("frozen") is True,
        "V3.2 controller binding changed",
    )
    _require(
        bindings.get("parameter_updates") is False
        and bindings.get("optimizer_created") is False
        and bindings.get("test_time_parameter_updates") is False,
        "all learned components must remain frozen",
    )

    evaluation = value.get("evaluation", {})
    _require(tuple(evaluation.get("seeds", ())) == EVALUATION_SEEDS, "seed grid changed")
    _require(tuple(evaluation.get("conditions", ())) == CONDITION_IDS, "conditions changed")
    _require(tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "modes changed")
    _require(tuple(evaluation.get("controllers", ())) == CONTROLLER_IDS, "controllers changed")
    _require(evaluation.get("formal_successor_mode") == "predicted", "formal mode changed")
    _require(
        evaluation.get("classification")
        == {
            "reader": "t7_repaired",
            "input": "the real successor RGB from each fresh root's factual L1 WIN event",
            "expected_rows": 1280,
            "metrics": [
                "cross_entropy",
                "balanced_accuracy",
                "correct_class_probability",
                "confusion_matrix",
                "twin_both_correct",
                "paired_twin_logit_gap",
            ],
            "role": "fresh readout distribution-shift gate; it cannot select or retrain a reader",
        },
        "fresh T7 distribution-shift check changed",
    )
    _require(
        evaluation.get("condition_definitions")
        == {
            "learned": "frozen T7 logits from the query root's correct-target final real L1 WIN successor",
            "uniform": "fixed probability [0.5,0.5]",
            "opposite": "frozen T7 logits from the same root's opposite-target final real L1 WIN successor while query target stays fixed",
            "same_color_donor": "frozen T7 logits from the paired donor root's same-target final real L1 WIN successor",
            "oracle": "evaluator-only one-hot probability for the query target",
            "oracle_opposite": "evaluator-only one-hot probability for the opposite target while the query stays fixed",
        }
        and evaluation.get("same_color_donor_rule")
        == "sort root IDs, form non-overlapping adjacent dyads and use the other member bidirectionally; never choose by outcome",
        "belief intervention definitions changed",
    )
    _require(
        evaluation.get("strict_pairing")
        == "same root, seed, target, belief condition and successor mode are evaluated under both controllers"
        and evaluation.get("expected_episode_rows") == 30720,
        "paired episode grid changed",
    )
    _require(
        evaluation.get("primary_level") == 2
        and evaluation.get("primary_metric")
        == "efficiency = success * (oracle_steps / actual_steps)^2"
        and evaluation.get("primary_comparison")
        == {
            "condition": "learned",
            "successor_mode": "predicted",
            "contrast": "cycle_aware minus greedy",
            "metric": "efficiency",
        }
        and evaluation.get("action_cap") == "ceil(3.0 * oracle_steps)"
        and evaluation.get("action_cap_oracle_factor") == 3.0,
        "primary metric or action budget changed",
    )
    definitions = evaluation.get("controller_definitions", {})
    _require(
        definitions.get("greedy")
        == {
            "selection": "highest action score",
            "score_tie_break": "first action in registered action order",
            "memory": "none",
        },
        "greedy paired control changed",
    )
    cycle = definitions.get("cycle_aware", {})
    _require(
        cycle.get("state_identity") == "exact frame ID of the current real RGB"
        and cycle.get("per_state_memory") == "execution count for each registered action"
        and cycle.get("selection")
        == "restrict to actions with the minimum execution count at the current frame ID, then select the highest action score"
        and cycle.get("score_tie_break") == "first action in registered action order"
        and cycle.get("count_update")
        == "increment only the action actually executed in the real environment, after selection"
        and cycle.get("predicted_event_writes") is False
        and cycle.get("reset")
        == "empty memory at the start of every episode, condition, successor mode and controller"
        and cycle.get("learned_parameters_or_hyperparameters") is False,
        "cycle-aware intervention changed",
    )
    _require(
        evaluation.get("directional_flip")
        == "the positive condition first reaches the query target and its opposite condition first reaches the other visible target; either run reaching no target first makes the indicator zero"
        and evaluation.get("oracle_pair_routing_goal_reach")
        == "under cycle_aware predicted successors, indicator that the first visible target equals the belief-indicated target: query target for oracle and opposite target for oracle_opposite; average 2 targets x 5 seeds x 2 oracle conditions within each root; this is not final environment success"
        and evaluation.get("oracle_headroom")
        == "under cycle_aware predicted successors, mean oracle efficiency minus mean uniform efficiency"
        and evaluation.get("recovery_ratio")
        == "under cycle_aware predicted successors and within each root-bootstrap resample, divide mean learned-minus-uniform efficiency by mean oracle-minus-uniform efficiency; a non-positive denominator fails",
        "registered mechanism estimands changed",
    )
    _require(
        evaluation.get("bootstrap_unit")
        == "base_game_root except same-color donor uses its registered donor dyad"
        and evaluation.get("bootstrap_resamples") == 5000
        and evaluation.get("bootstrap_seed") == 2026081891
        and evaluation.get("all_registered_episodes_remain_in_denominator") is True
        and evaluation.get("invalid_or_timeout_score") == 0.0,
        "registered inference or analysis denominator changed",
    )
    _require(
        evaluation.get("diagnostics")
        == {
            "formal_role": "descriptive only; cannot replace a qualification gate",
            "graph_ceiling": "exact state-graph policy under the same action cap and first-target routing definition",
            "loop_metrics": [
                "first repeated real frame ID",
                "two-to-four-step short loop",
                "fraction of episodes with any repeated real frame ID",
            ],
            "failure_stages": [
                "never_reached_button",
                "reached_button_but_door_not_opened",
                "door_opened_but_not_crossed",
                "door_crossed_but_routing_goal_not_first_reached",
                "routing_goal_first_reached",
            ],
            "report_by_successor_mode": True,
        },
        "descriptive diagnostic definitions changed",
    )
    qualification = value.get("qualification", {})
    _require(
        qualification
        == {
            "requires_all": True,
            "source_readout_gate": "the frozen V3.2.1 source receipt satisfies its registered twin_both_correct full-data and leave-one-seed-out thresholds",
            "fresh_twin_both_correct": "root-bootstrap CI95 lower bound for frozen t7_repaired on fresh V3.2.2 WIN frames is greater than 0.5",
            "primary_cycle_aware_gain": "root-paired bootstrap CI95 lower bound of learned predicted cycle_aware-minus-greedy efficiency is greater than 0",
            "oracle_headroom": "root-bootstrap CI95 lower bound under cycle_aware predicted successors is greater than 0",
            "oracle_directional_flip_ceiling": "root-bootstrap CI95 lower bound under cycle_aware predicted successors is greater than 0.5",
            "recovery_ratio": "root-bootstrap CI95 lower bound under cycle_aware predicted successors is greater than 0.5",
            "opposite_directional_flip": "root-bootstrap CI95 lower bound under cycle_aware predicted successors is greater than 0.5",
            "same_color_donor_minus_uniform": "donor-dyad-bootstrap CI95 lower bound under cycle_aware predicted successors is greater than 0",
            "oracle_pair_routing_goal_reach": "under cycle_aware predicted successors, score oracle against the query target and oracle_opposite against the opposite target, average both oracle conditions with both target twins and all seeds within each root, then require the root-bootstrap CI95 lower bound to be greater than 0.5",
            "leave_one_seed_out": "remove each registered seed in turn and recompute fresh twin_both_correct, the primary controller gain, oracle headroom, recovery ratio, learned directional flip, oracle directional flip ceiling, same-color-donor-minus-uniform and oracle-pair routing-goal reach point estimates; every omission must remain on the qualifying side of its registered threshold; the inherited source readout LOSO gate must also pass",
            "formal_data": "fresh V3.2.2 confirmation only",
            "real_successor_role": "diagnosis only and never a substitute for a failed predicted-successor gate",
            "graph_or_failure_diagnostic_role": "diagnosis only and never a substitute for a failed qualification gate",
            "statuses": [
                "reader_distribution_shift_no_go",
                "downstream_no_go",
                "controller_no_gain",
                "cycle_aware_controller_qualified_for_v3_3",
            ],
            "status_rule": "reader_distribution_shift_no_go if either source or fresh readout gate fails; otherwise controller_no_gain if the primary gain gate fails; otherwise downstream_no_go if any remaining fresh mechanism, routing or LOSO gate fails; otherwise cycle_aware_controller_qualified_for_v3_3",
        },
        "qualification thresholds or status ordering changed",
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
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ContractError(f"{path}:{line_number} is not an object")
            rows.append(row)
    return rows
