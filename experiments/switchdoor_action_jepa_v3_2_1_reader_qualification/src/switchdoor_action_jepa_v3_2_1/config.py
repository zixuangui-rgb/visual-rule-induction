from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-2-1-reader-qualification"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGET_COLORS = ("green", "blue")
READER_IDS = ("t7_repaired", "l7", "l24")
CONDITION_IDS = (
    "learned",
    "uniform",
    "opposite",
    "same_color_donor",
    "oracle",
    "oracle_opposite",
)
SUCCESSOR_MODES = ("predicted", "real")
TRAINING_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)


class ContractError(ValueError):
    """A scientific contract or fixed-denominator invariant failed."""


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
    )
    recipes = data.get("predecessor_exclusions")
    _require(isinstance(recipes, list) and len(recipes) == 4, "four predecessor banks required")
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
    _require(
        data.get("expected_predecessor_union_d4_orbit_count") == 3168,
        "predecessor D4 union changed",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported schema_version")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")

    diagnostics = value.get("diagnostics", {}).get("legacy_v3_2", {})
    micro = diagnostics.get("micro_overfit", {})
    extension = diagnostics.get("old_t7_extension", {})
    _require(
        micro.get("reader_id") == "t7_repaired"
        and micro.get("roots") == 16
        and micro.get("frames") == 32
        and micro.get("batch_frames") == 32
        and micro.get("steps") == 1000
        and micro.get("seed") == 2026081781,
        "micro-overfit diagnostic changed",
    )
    _require(
        extension.get("reader_id") == "t7_repaired"
        and extension.get("seed") == 2026081782
        and extension.get("train_batch_frames") == 128
        and extension.get("total_steps") == 400
        and extension.get("snapshots") == [40, 100, 200, 400]
        and extension.get("checkpoint_use") == "none",
        "legacy T7 extension diagnostic changed",
    )

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "task must remain 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "action order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 2, "reader qualification uses L1 and L2")
    _require(task.get("render_resolution") == 448, "render_resolution changed")

    data = value.get("data", {})
    _require(
        data.get("root_counts") == {"train": 512, "selection": 128, "confirmation": 128},
        "fresh root counts changed",
    )
    _require(
        data.get("generation_seeds")
        == {"train": 2026081711, "selection": 2026081712, "confirmation": 2026081713},
        "generation seeds changed",
    )
    _require(data.get("oracle_action_range") == [8, 24], "oracle action range changed")
    _require(data.get("maximum_extra_walls") == 3, "layout generator changed")
    _require(data.get("split_unit") == "base_game_root", "split unit changed")
    _require(data.get("independent_unit") == "base_game_root", "independent unit changed")
    _require(data.get("belief_rows_per_root") == 2, "each root must contain one twin pair")
    _require(data.get("d4_equivalent_layouts_share_a_split") is True, "D4 isolation required")
    _require(data.get("expected_current_d4_orbit_count") == 1536, "current bank size changed")
    _validate_predecessors(data)

    encoder = value.get("encoder", {})
    canonical = {
        "model_id": "facebookresearch/vjepa2_1_vit_base_384",
        "architecture": "ViT-B/16",
        "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
        "checkpoint_key": "ema_encoder",
        "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
        "model_input_size": 384,
        "native_patch_grid": [24, 24],
        "pooled_patch_grid": [7, 7],
        "native_output_shape": [576, 768],
        "pooled_output_shape": [49, 768],
        "cache_dtype": "float16",
        "single_forward_emits_both_grids": True,
        "frozen": True,
    }
    _require(
        all(encoder.get(key) == expected for key, expected in canonical.items()),
        "frozen dual-grid encoder contract changed",
    )

    readers = value.get("readers", {})
    _require(tuple(readers) == READER_IDS, "reader order or identities changed")
    _require(
        readers["t7_repaired"].get("kind") == "v3_2_transformer_attention"
        and readers["t7_repaired"].get("token_grid") == [7, 7]
        and readers["t7_repaired"].get("input_shape") == [49, 768]
        and readers["t7_repaired"].get("hidden_dim") == 128
        and readers["t7_repaired"].get("transformer_layers") == 2
        and readers["t7_repaired"].get("attention_heads") == 4
        and readers["t7_repaired"].get("feedforward_dim") == 256
        and readers["t7_repaired"].get("dropout") == 0.0
        and readers["l7"].get("kind") == "lightweight_content_attention"
        and readers["l7"].get("token_grid") == [7, 7]
        and readers["l7"].get("input_shape") == [49, 768]
        and readers["l24"].get("kind") == "lightweight_content_attention"
        and readers["l24"].get("token_grid") == [24, 24]
        and readers["l24"].get("input_shape") == [576, 768]
        and readers["l7"].get("token_hidden_dim") == 32
        and readers["l24"].get("token_hidden_dim") == 32
        and readers["l7"].get("absolute_position_embedding") is False
        and readers["l24"].get("absolute_position_embedding") is False,
        "reader architectures changed",
    )

    training = value.get("training", {})
    _require(tuple(training.get("seeds", ())) == TRAINING_SEEDS, "training seeds changed")
    recipe = training.get("reader", {})
    _require(
        recipe.get("optimizer") == "AdamW"
        and recipe.get("epochs") == 64
        and recipe.get("batch_root_count") == 16
        and recipe.get("frames_per_batch") == 32
        and recipe.get("steps_per_epoch") == 32
        and recipe.get("optimizer_steps") == 2048
        and recipe.get("learning_rate") == 0.0003
        and recipe.get("weight_decay") == 0.0001
        and recipe.get("gradient_clip") == 1.0
        and recipe.get("loss") == "mean cross entropy over the two target labels"
        and recipe.get("pairwise_auxiliary_loss") is False
        and recipe.get("early_stopping") is False
        and recipe.get("best_epoch_or_seed_selection") is False
        and recipe.get("common_data_order_across_readers_within_seed") is True,
        "reader training budget changed",
    )
    external = training.get("external_v3_2", {})
    _require(
        external.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-explicit-belief"
        and external.get("source_scientific_config_sha256")
        == "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"
        and external.get("checkpoint_relative_template") == "seed_{seed}.pt"
        and external.get("seed_mapping") == "identity"
        and external.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-v1"
        and external.get("loaded_components")
        == ["predictor", "dual_value", "residual_scale", "encoder_identity"]
        and external.get("excluded_component") == "legacy belief_head"
        and external.get("all_loaded_components_frozen") is True,
        "external V3.2 controller binding changed",
    )
    _require(
        training.get("gradient_to_encoder_predictor_or_value") is False, "gradient boundary changed"
    )

    selection = value.get("selection", {})
    _require(tuple(selection.get("candidate_readers", ())) == READER_IDS, "selection grid changed")
    _require(
        tuple(selection.get("exact_numeric_tie_priority", ())) == READER_IDS, "tie order changed"
    )
    _require(
        selection.get("metric")
        == "root-mean classification cross entropy; first average the two target twins and all five registered seeds within each root, then average roots"
        and selection.get("winner") == "the reader with the numerically lowest metric"
        and selection.get("tie_tolerance") == 0.0
        and selection.get("uses_closed_loop_metrics") is False
        and selection.get("uses_confirmation") is False
        and selection.get("always_freeze_one_winner") is True,
        "winner selection rule changed",
    )

    evaluation = value.get("evaluation", {})
    _require(tuple(evaluation.get("conditions", ())) == CONDITION_IDS, "conditions changed")
    _require(tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "modes changed")
    _require(evaluation.get("formal_successor_mode") == "predicted", "formal mode changed")
    _require(
        evaluation.get("closed_loop_reader") == "selection winner only", "winner-only loop required"
    )
    _require(
        evaluation.get("classification", {}).get("confirmation_readers") == list(READER_IDS)
        and evaluation.get("primary_level") == 2
        and evaluation.get("primary_metric")
        == "efficiency = success * (oracle_steps / actual_steps)^2"
        and evaluation.get("action_cap_oracle_factor") == 3.0
        and evaluation.get("tie_break") == "first action in registered action order"
        and evaluation.get("bootstrap_unit")
        == "base_game_root except same-color donor uses its registered donor dyad"
        and evaluation.get("bootstrap_resamples") == 5000
        and evaluation.get("bootstrap_seed") == 2026081791,
        "evaluation or bootstrap recipe changed",
    )
    _require(
        evaluation.get("condition_definitions")
        == {
            "learned": "winner logits from the query root's correct-target final real L1 WIN successor",
            "uniform": "fixed probability [0.5,0.5]",
            "opposite": "winner logits from the same root's opposite-target final real L1 WIN successor while query target stays fixed",
            "same_color_donor": "winner logits from the paired donor root's same-target final real L1 WIN successor",
            "oracle": "evaluator-only one-hot probability for the query target",
            "oracle_opposite": "evaluator-only one-hot probability for the opposite target while the query stays fixed",
        }
        and evaluation.get("same_color_donor_rule")
        == "sort root IDs, form non-overlapping adjacent dyads and use the other member bidirectionally; never choose by outcome"
        and evaluation.get("opposite_directional_flip")
        == "learned first reaches the query target and opposite first reaches the other visible target; either run reaching no target makes the indicator zero"
        and evaluation.get("oracle_directional_flip_ceiling")
        == "oracle first reaches the query target and oracle_opposite first reaches the other visible target under the same paired definition"
        and evaluation.get("oracle_headroom")
        == "mean oracle efficiency minus mean uniform efficiency under predicted successors"
        and evaluation.get("recovery_ratio")
        == "for each root-bootstrap resample, divide mean learned-minus-uniform efficiency by mean oracle-minus-uniform efficiency; a non-positive denominator fails qualification",
        "registered intervention or estimand definition changed",
    )
    _require(
        evaluation.get("all_registered_episodes_remain_in_denominator") is True
        and evaluation.get("test_time_parameter_updates") is False,
        "frozen fixed-denominator evaluation required",
    )
    qualification = value.get("qualification", {})
    _require(
        qualification
        == {
            "requires_all": True,
            "twin_both_correct": "root-bootstrap CI95 lower bound is greater than 0.5",
            "oracle_headroom": "root-bootstrap CI95 lower bound of oracle-minus-uniform efficiency is greater than 0",
            "oracle_directional_flip_ceiling": "root-bootstrap CI95 lower bound is greater than 0.5",
            "recovery_ratio": "root-bootstrap CI95 lower bound is greater than 0.5",
            "opposite_directional_flip": "root-bootstrap CI95 lower bound is greater than 0.5",
            "same_color_donor_minus_uniform": "donor-dyad-bootstrap CI95 lower bound is greater than 0",
            "oracle_failure_interpretation": "if oracle headroom or oracle directional flip ceiling fails, the learned closed-loop mechanism result is indeterminate and the experiment cannot qualify",
            "leave_one_seed_out": "remove each registered training seed in turn and recompute the twin_both_correct point estimate, oracle headroom, recovery ratio, learned opposite directional flip, oracle directional flip ceiling and same-color-donor-minus-uniform point estimate; all five omissions must remain on the qualifying side of their registered thresholds; no LOSO confidence interval is computed",
        },
        "qualification contract changed",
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
