from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-1-paired-history"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGET_COLORS = ("green", "blue")
ARM_IDS = (
    "a0_legacy_joint_fqi",
    "a1_paired_gru",
    "a2_paired_evidence_memory",
    "b_no_history",
)


class ContractError(ValueError):
    """A scientific contract, identity, or fixed-denominator check failed."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the single machine-readable scientific contract and fail closed."""

    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported config schema")
    _require(value.get("protocol_id") == PROTOCOL_ID, "wrong protocol_id")

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "registered task is 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "five-action order changed")
    _require(tuple(task.get("target_colors", ())) == TARGET_COLORS, "target order changed")
    _require(task.get("levels_per_game") == 3, "each root must contain L1/L2/L3")
    resolution = task.get("render_resolution")
    _require(
        isinstance(resolution, int) and not isinstance(resolution, bool) and resolution > 0,
        "render_resolution must be a positive integer",
    )
    _require(resolution % 7 == 0, "render_resolution must be divisible by seven")

    data = value.get("data", {})
    _require(
        data.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128},
        "registered fresh split sizes changed",
    )
    _require(set(data.get("generation_seeds", {})) == set(SPLITS), "split seeds incomplete")
    _require(len(set(data["generation_seeds"].values())) == 3, "split seeds must differ")
    _require(tuple(data.get("query_levels", ())) == (2, 3), "query levels changed")
    _require(data.get("return_gamma") == 0.95, "registered gamma changed")
    _require(data.get("split_unit") == "base_game_root", "split unit changed")
    _require(data.get("d4_equivalent_layouts_share_a_split") is True, "D4 isolation required")
    predecessor = data.get("predecessor_exclusion", {})
    _require(
        predecessor.get("protocol_id") == "switchdoor-action-jepa-v3-history-goal"
        and predecessor.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128}
        and predecessor.get("generation_seeds")
        == {"train": 2026081311, "selection": 2026081312, "confirmation": 2026081313}
        and predecessor.get("oracle_action_range") == [8, 24]
        and predecessor.get("maximum_extra_walls") == 3
        and predecessor.get("expected_d4_orbit_count") == 864
        and predecessor.get("d4_orbit_set_sha256")
        == "4445b8fdf6428d19c8ecd93b83fc48296e6834525e1fe8b6cec6f0b6d192e16c",
        "registered v3 D4 exclusion recipe changed",
    )
    oracle_range = data.get("oracle_action_range")
    _require(
        isinstance(oracle_range, list)
        and len(oracle_range) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in oracle_range)
        and 0 < oracle_range[0] <= oracle_range[1],
        "oracle_action_range must be [positive_min,max]",
    )
    _require(
        isinstance(data.get("maximum_extra_walls"), int) and data["maximum_extra_walls"] >= 0,
        "maximum_extra_walls must be non-negative",
    )

    training = value.get("training", {})
    seeds = training.get("seeds")
    _require(
        isinstance(seeds, list)
        and len(seeds) == 5
        and len(set(seeds)) == 5
        and all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds),
        "exactly five distinct integer training seeds are required",
    )
    _require(tuple(training.get("arms", ())) == ARM_IDS, "registered training arms changed")
    paired = training.get("paired", {})
    for key in (
        "bellman_weight",
        "delta_weight",
        "ranking_weight",
        "critical_weight",
        "margin",
    ):
        _require(
            isinstance(paired.get(key), (int, float))
            and not isinstance(paired.get(key), bool)
            and paired[key] >= 0,
            f"training.paired.{key} must be non-negative",
        )
    fraction = paired.get("critical_batch_fraction")
    _require(
        isinstance(fraction, (int, float)) and not isinstance(fraction, bool) and 0 < fraction < 1,
        "critical_batch_fraction must lie strictly between zero and one",
    )
    _require(
        paired.get("sampling_replacement_across_batches") is True
        and paired.get("steps_per_epoch") == "ceil(paired_train_rows / batch_size)",
        "registered paired sampling budget changed",
    )
    _require(
        value.get("model", {}).get("no_history_transformer_layers") == 6,
        "no-history capacity-match depth must be six layers",
    )
    _require(
        value.get("model", {}).get("no_history_parameter_ratio_to_a1") == [0.95, 1.05],
        "registered no-history/A1 parameter ratio interval changed",
    )

    evaluation = value.get("evaluation", {})
    _require(tuple(evaluation.get("formal_arms", ())) == ARM_IDS, "formal arms changed")
    _require(
        tuple(evaluation.get("history_conditions", ())) == ("correct", "opposite", "reset"),
        "history intervention changed",
    )
    _require(
        tuple(evaluation.get("successor_modes", ())) == ("predicted", "real"),
        "successor modes changed",
    )
    _require(evaluation.get("primary_arm") == "a1_paired_gru", "primary arm changed")
    _require(
        isinstance(evaluation.get("bootstrap_resamples"), int)
        and evaluation["bootstrap_resamples"] >= 1000,
        "bootstrap_resamples must be at least 1000",
    )
    _require(
        isinstance(evaluation.get("bootstrap_seed"), int),
        "bootstrap_seed must be an integer",
    )
    encoder = value.get("encoder", {})
    _require(encoder.get("frozen") is True, "visual encoder must be frozen")
    _require(encoder.get("output_shape") == [49, 768], "latent shape must be [49,768]")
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
