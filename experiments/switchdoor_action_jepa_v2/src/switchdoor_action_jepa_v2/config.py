from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PROTOCOL_ID = "switchdoor-action-jepa-v2"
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
    if set(value["data"].get("layout_set_sha256", {})) != set(SPLITS):
        raise ContractError("layout-set identities must define every split")
    denylist = value["data"].get("confirmation_d4_denylist", {})
    if denylist.get("source_protocol") != "switchdoor-action-jepa-v1":
        raise ContractError("v2 confirmation must denylist every v1 layout orbit")
    if set(denylist.get("root_counts", {})) != set(SPLITS) or set(
        denylist.get("generation_seeds", {})
    ) != set(SPLITS):
        raise ContractError("v1 confirmation denylist recipe is incomplete")
    if denylist.get("oracle_action_range") != [6, 18] or denylist.get("maximum_extra_walls") != 3:
        raise ContractError("v1 confirmation denylist generation recipe changed")
    if denylist.get("orbit_set_sha256") != (
        "4100da4bc31c634c32ed56e7e1f6105e619ff88fabc0595bbca2644486ea3995"
    ):
        raise ContractError("v1 layout-orbit denylist identity changed")
    if value["encoder"]["output_shape"] != [49, 768]:
        raise ContractError("the latent contract must be [49,768]")
    if value["encoder"].get("frozen") is not True:
        raise ContractError("the visual encoder must remain frozen")
    if (
        not isinstance(value["encoder"].get("source_commit"), str)
        or len(value["encoder"]["source_commit"]) != 40
    ):
        raise ContractError("the V-JEPA source commit must be registered")
    seeds = value["training"]["seeds"]
    if not isinstance(seeds, list) or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ContractError("exactly five unique training seeds are required")
    arms = value["evaluation"]["arms"]
    if arms != ["jepa_oracle", "direct_q_oracle", "jepa_terminal", "direct_q_terminal"]:
        raise ContractError("the registered 2x2 arm grid changed")
    if value["data"]["root_counts"] != {
        "train": 256,
        "selection": 64,
        "confirmation": 256,
    }:
        raise ContractError("the registered layout-root counts changed")
    if value["training"]["oracle_value"]["epochs"] != 20:
        raise ContractError("oracle Value must train for 20 epochs")
    if value["training"]["oracle_value"].get("selection_interval_epochs") != 1:
        raise ContractError("oracle Value selection interval changed")
    if value["training"]["oracle_direct_q"]["epochs"] != 40:
        raise ContractError("oracle Direct-Q must train for 40 epochs")
    if value["training"]["oracle_direct_q"].get("selection_interval_epochs") != 2:
        raise ContractError("oracle Direct-Q selection interval changed")
    if value["training"].get("oracle_return_gamma") != 0.95:
        raise ContractError("oracle return gamma changed")
    if value["training"].get("checkpoint_selection") != (
        "fixed common candidate t=20 for every seed and all four arms; selection is reported "
        "diagnostically and never selects different arm/seed epochs"
    ):
        raise ContractError("the common fixed-candidate rule changed")
    for name, epochs_per_round in (("terminal_value", 1), ("terminal_direct_q", 2)):
        arm = value["training"][name]
        if arm.get("bellman_rounds") != 20 or arm.get("epochs_per_round") != epochs_per_round:
            raise ContractError(f"{name} fitted-Bellman budget changed")
        if arm.get("gamma") != 0.95:
            raise ContractError(f"{name} gamma changed")
        if arm.get("terminal_reward") != 1.0 or arm.get("nonterminal_reward") != 0.0:
            raise ContractError(f"{name} reward definition changed")
    if any(
        value["training"][name].get("target_update") != "synchronous_round_frozen"
        for name in ("terminal_value", "terminal_direct_q")
    ):
        raise ContractError("terminal fitted-Bellman target schedule changed")
    matched_q = value["model"]
    if (
        matched_q.get("matched_q_hidden_dim"),
        matched_q.get("matched_q_transformer_layers"),
        matched_q.get("matched_q_attention_heads"),
        matched_q.get("matched_q_feedforward_dim"),
    ) != (192, 2, 6, 448):
        raise ContractError("the registered matched Direct-Q architecture changed")
    if matched_q.get("capacity_match_relative_tolerance") != 0.05:
        raise ContractError("the capacity-match tolerance changed")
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
