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
    "win_only",
    "oracle",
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


def _positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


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
    _require(tuple(task.get("statuses", ())) == STATUSES, "status order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 2, "V3.3 uses exactly L1 and L2")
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
    _validate_predecessors(data)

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
    _require(model.get("successor_feature_dim") == 128, "frame evidence dimension changed")
    for key in ("action_embedding_dim", "status_embedding_dim", "event_dim", "memory_dim"):
        _require(isinstance(model.get(key), int) and model[key] > 0, f"history_model.{key} invalid")
    _require(model.get("gru_layers") == 1 and model.get("dropout") == 0.0, "GRU changed")
    _require(model.get("belief_output") == ["p_green", "p_blue"], "belief order changed")
    _require(model.get("query_context_update") == "none", "query history updates are excluded")

    training = value.get("training", {})
    _require(tuple(training.get("seeds", ())) == TRAINING_SEEDS, "training seed grid changed")
    external = training.get("external_v3_2", {})
    _require(
        external.get("source_protocol_id") == "switchdoor-action-jepa-v3-2-explicit-belief"
        and external.get("source_scientific_config_sha256")
        == "0589cb63aea074710644d20048c79d64f88b03df3309aa30f0fdb559893fbb9e"
        and external.get("checkpoint_relative_template") == "seed_{seed}.pt"
        and external.get("seed_mapping") == "identity"
        and external.get("required_checkpoint_schema") == "switchdoor-action-jepa-v3-2-v1"
        and external.get("frozen") is True
        and external.get("retrain_in_v3_3") is False
        and external.get("gradient_to_external_components") is False,
        "external V3.2 binding changed",
    )
    history = training.get("history", {})
    _require(
        history.get("optimizer") == "AdamW"
        and history.get("epochs") == 20
        and history.get("batch_size") == 16
        and history.get("loss") == "balanced_cross_entropy"
        and history.get("input_condition") == "correct"
        and history.get("stratum_count") == 16
        and history.get("samples_per_stratum_per_full_batch") == 1
        and history.get("sampling_replacement_within_epoch") is False
        and history.get("steps_per_epoch") == 128,
        "history training budget or sampling changed",
    )
    for key in ("learning_rate", "weight_decay", "gradient_clip"):
        _require(_positive_number(history.get(key)), f"training.history.{key} invalid")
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
    _require(tuple(evaluation.get("successor_modes", ())) == SUCCESSOR_MODES, "modes changed")
    _require(
        evaluation.get("formal_condition") == "correct"
        and evaluation.get("formal_successor_mode") == "predicted"
        and evaluation.get("formal_delay_events") == 24
        and evaluation.get("primary_level") == 2,
        "formal evaluation cell changed",
    )
    _require(_positive_number(evaluation.get("action_cap_oracle_factor")), "invalid action cap")
    _require(
        isinstance(evaluation.get("bootstrap_resamples"), int)
        and evaluation["bootstrap_resamples"] >= 1000
        and isinstance(evaluation.get("bootstrap_seed"), int),
        "bootstrap recipe invalid",
    )
    qualification = evaluation.get("qualification", {})
    _require(
        qualification.get("requires_all") is True
        and all(
            key in qualification
            for key in ("efficiency", "mechanism", "cross_layout", "evidence_content")
        ),
        "all four qualification gates are required",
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
