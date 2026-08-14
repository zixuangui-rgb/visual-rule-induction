from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-2-explicit-belief"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGET_COLORS = ("green", "blue")
CONDITION_IDS = ("oracle", "learned", "uniform", "opposite", "same_color_donor")
SUCCESSOR_MODES = ("real", "predicted")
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


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _validate_predecessors(data: Mapping[str, Any]) -> None:
    recipes = data.get("predecessor_exclusions")
    _require(isinstance(recipes, list) and len(recipes) == 2, "v3/v3.1 exclusions required")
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
    )
    for index, (recipe, registered) in enumerate(zip(recipes, expected, strict=True)):
        protocol, seeds, digest = registered
        _require(
            recipe.get("protocol_id") == protocol
            and recipe.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128}
            and recipe.get("generation_seeds") == seeds
            and recipe.get("oracle_action_range") == [8, 24]
            and recipe.get("maximum_extra_walls") == 3
            and recipe.get("expected_d4_orbit_count") == 864
            and recipe.get("d4_orbit_set_sha256") == digest,
            f"predecessor exclusion {index} changed",
        )
    _require(
        recipes[1].get("depends_on_prior_exclusions") == ["switchdoor-action-jepa-v3-history-goal"],
        "v3.1 predecessor dependency changed",
    )
    _require(
        data.get("expected_predecessor_union_d4_orbit_count") == 1728,
        "predecessor union size changed",
    )


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the single machine-readable scientific contract."""

    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported config schema")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "registered task is 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "action order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 3, "each root must contain L1/L2/L3")
    resolution = task.get("render_resolution")
    _require(
        isinstance(resolution, int)
        and not isinstance(resolution, bool)
        and resolution > 0
        and resolution % 7 == 0,
        "render_resolution must be a positive multiple of seven",
    )

    data = value.get("data", {})
    _require(
        data.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128},
        "registered root counts changed",
    )
    _require(
        data.get("generation_seeds")
        == {"train": 2026081511, "selection": 2026081512, "confirmation": 2026081513},
        "registered generation seeds changed",
    )
    _require(data.get("oracle_action_range") == [8, 24], "oracle action range changed")
    _require(data.get("maximum_extra_walls") == 3, "extra-wall generator changed")
    _require(tuple(data.get("query_levels", ())) == (2, 3), "query levels changed")
    _require(data.get("return_gamma") == 0.95, "graph-return gamma changed")
    _require(_positive_number(data.get("graph_return_tie_tolerance")), "invalid tie tolerance")
    _require(data.get("split_unit") == "base_game_root", "split unit changed")
    _require(data.get("d4_equivalent_layouts_share_a_split") is True, "D4 isolation required")
    _require(
        data.get("enumerate_all_reachable_query_states_and_actions") is True,
        "complete query graph is required",
    )
    _require(
        "empty intersection" in str(data.get("strict_disagreement_definition")),
        "strict disagreement must mean disjoint optimal sets",
    )
    _validate_predecessors(data)

    encoder = value.get("encoder", {})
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
    _require(
        all(encoder.get(key) == expected for key, expected in canonical_encoder.items()),
        "canonical frozen V-JEPA feature contract changed",
    )

    model = value.get("model", {})
    for key in (
        "hidden_dim",
        "action_embedding_dim",
        "transformer_layers",
        "attention_heads",
        "belief_attention_heads",
        "feedforward_dim",
    ):
        _require(isinstance(model.get(key), int) and model[key] > 0, f"model.{key} invalid")
    _require(model.get("belief_output") == ["p_green", "p_blue"], "belief order changed")
    _require(model.get("value_output") == ["V_green", "V_blue"], "value order changed")
    _require(model.get("query_context_update") == "none", "query updates are excluded")

    training = value.get("training", {})
    _require(tuple(training.get("seeds", ())) == TRAINING_SEEDS, "training seed grid changed")
    external = training.get("external_predictor", {})
    _require(
        external.get("source_protocol_id") == "switchdoor-action-jepa-v3-1-paired-history"
        and external.get("source_arm_id") == "a1_paired_gru"
        and external.get("source_scientific_config_sha256")
        == "47fe89e387b75e5bd2684ba9a8a8d14ea5706074ebb35d9ee7b16e36cde5ffe2"
        and external.get("seed_mapping") == "identity"
        and external.get("checkpoint_relative_template") == "a1_paired_gru/seed_{seed}.pt"
        and external.get("frozen") is True
        and external.get("retrain_in_v3_2") is False
        and external.get("value_gradient_to_predictor") is False,
        "external V3.1 predictor binding changed",
    )
    belief, dual_value = training.get("belief", {}), training.get("value", {})
    _require(
        belief.get("optimizer") == "AdamW"
        and belief.get("epochs") == 20
        and belief.get("batch_size") == 128
        and belief.get("loss") == "balanced_cross_entropy"
        and belief.get("class_batch_fraction") == 0.5
        and belief.get("sampling_replacement_across_batches") is True,
        "belief training budget/sampling changed",
    )
    _require(
        dual_value.get("optimizer") == "AdamW"
        and dual_value.get("epochs") == 32
        and dual_value.get("batch_size") == 128
        and dual_value.get("regression_weight") == 1.0
        and dual_value.get("ranking_weight") == 1.0
        and dual_value.get("real_pred_mix") == 0.5
        and dual_value.get("strict_disagreement_batch_fraction") == 0.5
        and dual_value.get("sampling_replacement_across_batches") is True
        and dual_value.get("margin") == 0.05,
        "dual-value training budget/sampling changed",
    )
    for section_name, section in (("belief", belief), ("value", dual_value)):
        for key in ("learning_rate", "weight_decay", "gradient_clip"):
            _require(_positive_number(section.get(key)), f"training.{section_name}.{key} invalid")
    isolation = training.get("module_isolation", {})
    _require(
        isolation.get("belief_and_value_use_separate_optimizers") is True
        and isolation.get("belief_gradient_to_value") is False
        and isolation.get("value_gradient_to_belief") is False
        and isolation.get("gradient_to_encoder") is False
        and isolation.get("gradient_to_external_predictor") is False,
        "module isolation changed",
    )
    _require(
        training.get("choose_best_seed_epoch_or_checkpoint") is False,
        "confirmation-driven selection is forbidden",
    )
    _require(
        training.get("checkpoint_selection")
        == "fixed final registered epoch for BeliefHead and DualTargetValue for every seed; selection is diagnostic only",
        "fixed final-epoch selection changed",
    )

    evaluation = value.get("evaluation", {})
    _require(tuple(evaluation.get("conditions", ())) == CONDITION_IDS, "belief conditions changed")
    _require(
        tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "successor modes changed"
    )
    _require(evaluation.get("formal_condition") == "learned", "formal condition changed")
    _require(evaluation.get("formal_successor_mode") == "predicted", "formal mode changed")
    _require(
        evaluation.get("primary_level") == 2 and evaluation.get("diagnostic_level") == 3,
        "L2/L3 roles changed",
    )
    _require(_positive_number(evaluation.get("action_cap_oracle_factor")), "invalid action cap")
    _require(
        isinstance(evaluation.get("bootstrap_resamples"), int)
        and evaluation["bootstrap_resamples"] >= 1000
        and isinstance(evaluation.get("bootstrap_seed"), int),
        "bootstrap recipe invalid",
    )
    _require(
        evaluation.get("test_time_parameter_updates") is False
        and evaluation.get("query_events_update_belief") is False
        and evaluation.get("predicted_events_update_belief") is False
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
