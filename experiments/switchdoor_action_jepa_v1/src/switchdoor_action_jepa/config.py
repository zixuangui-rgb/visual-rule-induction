from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v1"
SPLITS = ("train", "selection", "confirmation")


class ContractError(ValueError):
    """The scientific input contract was violated."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return experiment_root() / "config" / "experiment.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = default_config_path() if path is None else Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("protocol_id") != PROTOCOL_ID:
        raise ContractError(f"{source} is not a {PROTOCOL_ID} config")
    if value.get("schema_version") != 1:
        raise ContractError("unsupported config schema")
    if tuple(value["task"]["actions"]) != (
        "MOVE_UP",
        "MOVE_DOWN",
        "MOVE_LEFT",
        "MOVE_RIGHT",
        "INTERACT",
    ):
        raise ContractError("the five-action order changed")
    if set(value["data"]["root_counts"]) != set(SPLITS):
        raise ContractError("root counts must define train/selection/confirmation")
    if set(value["data"]["generation_seeds"]) != set(SPLITS):
        raise ContractError("generation seeds must define every split")
    if value["encoder"]["output_shape"] != [49, 768]:
        raise ContractError("the latent contract must be [49,768]")
    if value["encoder"].get("frozen") is not True:
        raise ContractError("the visual encoder must remain frozen")
    if not isinstance(value["encoder"].get("source_commit"), str) or len(
        value["encoder"]["source_commit"]
    ) != 40:
        raise ContractError("the V-JEPA source commit must be registered")
    seeds = value["training"]["seeds"]
    if not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds):
        raise ContractError("training seeds must be non-empty and unique")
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
