from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v3-history-goal"
SPLITS = ("train", "selection", "confirmation")
ACTIONS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
TARGET_COLORS = ("green", "blue")


class ContractError(ValueError):
    """A scientific input or generated-data contract was violated."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the single machine-readable scientific contract."""

    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), "config root must be an object")
    _require(value.get("schema_version") == 1, "unsupported config schema")
    _require(value.get("protocol_id") == PROTOCOL_ID, f"config is not {PROTOCOL_ID}")

    task = value.get("task", {})
    _require(task.get("grid_size") == 7, "the registered task is 7x7")
    _require(tuple(task.get("actions", ())) == ACTIONS, "the five-action order changed")
    _require(
        tuple(task.get("target_colors", ())) == TARGET_COLORS,
        "the green/blue target order changed",
    )
    _require(task.get("levels_per_game") == 3, "each game must contain three levels")
    resolution = task.get("render_resolution")
    _require(
        isinstance(resolution, int) and not isinstance(resolution, bool) and resolution > 0,
        "render_resolution must be a positive integer",
    )
    _require(resolution % 7 == 0, "render_resolution must be divisible by seven")

    data = value.get("data", {})
    _require(
        data.get("root_counts") == {"train": 128, "selection": 32, "confirmation": 128},
        "the registered base-root counts changed",
    )
    _require(
        set(data.get("generation_seeds", {})) == set(SPLITS),
        "generation seeds must define every split",
    )
    _require(
        all(
            isinstance(seed, int) and not isinstance(seed, bool)
            for seed in data["generation_seeds"].values()
        ),
        "generation seeds must be integers",
    )
    oracle_range = data.get("oracle_action_range")
    _require(
        isinstance(oracle_range, list)
        and len(oracle_range) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in oracle_range)
        and 0 < oracle_range[0] <= oracle_range[1],
        "oracle_action_range must be [positive_min, max]",
    )
    extra_walls = data.get("maximum_extra_walls")
    _require(
        isinstance(extra_walls, int) and not isinstance(extra_walls, bool) and extra_walls >= 0,
        "maximum_extra_walls must be a non-negative integer",
    )
    _require(tuple(data.get("query_levels", ())) == (2, 3), "queries must cover L2 and L3")
    _require(data.get("return_gamma") == 0.95, "trajectory return gamma changed")
    _require(
        data.get("split_unit") in (None, "base_game_root"),
        "split_unit must be base_game_root",
    )
    _require(
        data.get("d4_equivalent_layouts_share_a_split") in (None, True),
        "D4-equivalent layouts must not cross splits",
    )

    training = value.get("training", {})
    _require(
        training.get("seeds")
        == [
            2026081331,
            2026081332,
            2026081333,
            2026081334,
            2026081335,
        ],
        "the five registered training seeds changed",
    )
    bellman_rounds = training.get("terminal_value", {}).get("bellman_rounds")
    _require(
        isinstance(bellman_rounds, int)
        and not isinstance(bellman_rounds, bool)
        and bellman_rounds >= 1,
        "terminal_value.bellman_rounds must be positive",
    )

    evaluation = value.get("evaluation", {})
    _require(
        evaluation.get("arms") == ["carry_history", "reset_history"],
        "the registered history intervention changed",
    )
    encoder = value.get("encoder", {})
    if encoder:
        _require(encoder.get("frozen") is True, "the visual encoder must remain frozen")
        _require(encoder.get("output_shape") == [49, 768], "latent contract must be [49,768]")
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
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {path}:{line_number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ContractError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(row)
    return rows
