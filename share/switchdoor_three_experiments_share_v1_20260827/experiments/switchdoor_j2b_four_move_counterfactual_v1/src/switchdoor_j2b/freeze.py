from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    experiment_root,
    load_config,
    paths,
    sha256_file,
    write_json,
)
from .dependency import j2a_root, verify_dependencies


def _validate_protocol_config(root: Path) -> dict[str, Any]:
    config = load_config(root)
    data = config.get("data", {})
    models = config.get("models", {})
    evaluation = config.get("evaluation", {})
    if config.get("protocol_id") != "switchdoor-j2b-four-move-counterfactual-v1":
        raise ContractError("unexpected J2b protocol ID")
    if "training" in config:
        raise ContractError("J2b is zero-shot and must not define training")
    if config.get("primary_condition") != "query_only":
        raise ContractError("J2b primary condition must be query_only")
    if config.get("conditions") != ["query_only", "history"]:
        raise ContractError("J2b condition set or order differs")
    if (
        data.get("split") != "confirmation"
        or int(data.get("root_count", -1)) != 128
        or int(data.get("roots_per_direction_x_rule_cell", -1)) != 16
    ):
        raise ContractError("J2b confirmation denominator differs")
    directions = data.get("query_directions")
    rules = data.get("rule_ids")
    if (
        directions != ["red_to_blue", "blue_to_red"]
        or rules != ["C0", "C1", "C2", "C3"]
        or len(directions) * len(rules) * 16 != 128
    ):
        raise ContractError("J2b frozen 2x4 allocation differs")
    if data.get("move_actions") != [
        "move_up",
        "move_down",
        "move_left",
        "move_right",
    ]:
        raise ContractError("J2b four-MOVE action order differs")
    if (
        data.get("assignment_schedule")
        != (
            "accepted_index_full_factorial_direction_x_rule_"
            "before_layout_sampling"
        )
        or data.get("support_actions") != ["interact", "interact"]
        or int(data.get("query_phase", -1)) != 0
        or data.get("query_door_state") != "both_closed"
        or int(data.get("moves_per_root", -1)) != 4
        or data.get("query_switch_requirement")
        != "all_four_neighbors_are_ordinary_floor"
        or data.get("confirmation_generated_only_after_j2b_freeze")
        is not True
    ):
        raise ContractError("J2b same-current data contract differs")
    if (
        models.get("checkpoint_conditions") != ["query_only", "history"]
        or models.get("checkpoint_seeds")
        != [2026072971, 2026072972, 2026072973]
        or models.get("zero_shot_no_parameter_updates") is not True
        or models.get("use_each_checkpoint_frozen_residual_scale") is not True
        or models.get("choose_best_seed") is not False
        or models.get("seed_ensemble") is not False
    ):
        raise ContractError("J2b frozen-model contract differs")
    if evaluation.get("primary_metric") != (
        "root_macro_centered_four_move_r2"
    ):
        raise ContractError("J2b primary metric differs")
    if evaluation.get("bootstrap_unit") != "root":
        raise ContractError("J2b bootstrap unit must be root")
    if evaluation.get("numerical_tolerances") != {
        "action_order_max_abs_difference": 1e-6,
        "collapsed_centered_r2_abs": 1e-8,
    }:
        raise ContractError("J2b frozen numerical tolerances differ")
    if evaluation.get("performance_gate", "missing") is not None:
        raise ContractError("J2b must not define a performance gate")
    return config


def _expected_checkpoint_identities(
    root: Path, config: dict[str, Any]
) -> set[str]:
    parent = j2a_root(root)
    return {
        str(
            (
                parent
                / "artifacts/checkpoints"
                / str(condition)
                / f"seed_{int(seed)}.pt"
            ).relative_to(root.parent)
        )
        for condition in config["models"]["checkpoint_conditions"]
        for seed in config["models"]["checkpoint_seeds"]
    }


def _validate_dependency_snapshot(
    root: Path,
    config: dict[str, Any],
    snapshot: dict[str, Any],
) -> None:
    checkpoints = snapshot.get("j2a_checkpoints")
    if not isinstance(checkpoints, dict):
        raise ContractError("dependency snapshot lacks J2a checkpoint identities")
    expected = _expected_checkpoint_identities(root, config)
    if set(checkpoints) != expected or len(checkpoints) != 6:
        raise ContractError("dependency snapshot does not bind exactly six checkpoints")
    for relative, digest in checkpoints.items():
        if (
            not isinstance(relative, str)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise ContractError("invalid checkpoint identity in dependency snapshot")


def _scientific_files(root: Path) -> list[Path]:
    files = [
        root / "config/experiment.json",
        root / "EXPERIMENT_PROTOCOL.zh.md",
        paths(root)["snapshot"],
    ]
    files.extend(sorted((root / "src").rglob("*.py")))
    return files


def _confirmation_or_evaluation_artifacts(root: Path) -> list[Path]:
    candidates = [
        paths(root)["roots"] / "confirmation.jsonl",
        paths(root)["frames"] / "confirmation.jsonl",
        paths(root)["episodes"] / "confirmation.jsonl",
        root / "data/audits/confirmation.json",
        paths(root)["evidence"],
        paths(root)["features"] / "FEATURE_INDEX.json",
        root / "results/FINAL_AUDIT.json",
    ]
    present = [path for path in candidates if path.exists()]
    image_root = paths(root)["images"]
    if image_root.exists() and any(path.is_file() for path in image_root.rglob("*")):
        present.append(image_root)
    feature_root = paths(root)["features"]
    if feature_root.exists() and any(feature_root.glob("*.npy")):
        present.append(feature_root)
    evaluation_root = paths(root)["evaluation"]
    if evaluation_root.exists() and any(
        path.is_file() for path in evaluation_root.rglob("*")
    ):
        present.append(evaluation_root)
    return present


def create_freeze(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    freeze_path = paths(root)["freeze"]
    if freeze_path.exists():
        raise ContractError("scientific freeze already exists")
    present = _confirmation_or_evaluation_artifacts(root)
    if present:
        relative = [
            str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
            for path in present
        ]
        raise ContractError(
            f"confirmation/evaluation exists before J2b freeze: {relative}"
        )
    config = _validate_protocol_config(root)
    live_snapshot = verify_dependencies(root, write_snapshot=True)
    snapshot_path = paths(root)["snapshot"]
    recorded_snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if recorded_snapshot != live_snapshot:
        raise ContractError("recorded dependency snapshot differs from live identity")
    _validate_dependency_snapshot(root, config, live_snapshot)
    files = _scientific_files(root)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise ContractError(f"cannot freeze; scientific files missing: {missing}")
    manifest = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "purpose": (
            "freeze the J2b protocol, all Python source, dependency snapshot, "
            "and six frozen J2a checkpoint identities before confirmation"
        ),
        "scientific_file_sha256": {
            str(path.relative_to(root)): sha256_file(path) for path in files
        },
        "dependency_snapshot_sha256": sha256_file(snapshot_path),
        "j2a_checkpoints": dict(
            sorted(live_snapshot["j2a_checkpoints"].items())
        ),
        "confirmation_absent_at_freeze": True,
        "evaluation_absent_at_freeze": True,
        "performance_gate": None,
    }
    write_json(freeze_path, manifest)
    return manifest


def verify_freeze(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    freeze_path = paths(root)["freeze"]
    if not freeze_path.is_file():
        raise ContractError("J2b scientific freeze is required")
    value = json.loads(freeze_path.read_text(encoding="utf-8"))
    config = _validate_protocol_config(root)
    if (
        value.get("schema_version") != 1
        or value.get("protocol_id") != config["protocol_id"]
        or value.get("confirmation_absent_at_freeze") is not True
        or value.get("evaluation_absent_at_freeze") is not True
        or value.get("performance_gate", "missing") is not None
    ):
        raise ContractError("J2b scientific freeze metadata differs")
    hashes = value.get("scientific_file_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ContractError("J2b scientific file hash map is missing")
    current_files = _scientific_files(root)
    current_relatives = {str(path.relative_to(root)) for path in current_files}
    if set(hashes) != current_relatives:
        raise ContractError("J2b scientific source set changed after freeze")
    for relative, expected in hashes.items():
        target = root / relative
        if (
            not isinstance(expected, str)
            or not target.is_file()
            or sha256_file(target) != expected
        ):
            raise ContractError(
                f"J2b scientific file changed after freeze: {relative}"
            )
    live_snapshot = verify_dependencies(root, write_snapshot=False)
    recorded_snapshot = json.loads(
        paths(root)["snapshot"].read_text(encoding="utf-8")
    )
    if recorded_snapshot != live_snapshot:
        raise ContractError("J2b dependency snapshot changed after freeze")
    _validate_dependency_snapshot(root, config, live_snapshot)
    if value.get("j2a_checkpoints") != live_snapshot["j2a_checkpoints"]:
        raise ContractError("frozen J2a checkpoint identity map differs")
    snapshot_sha = sha256_file(paths(root)["snapshot"])
    if value.get("dependency_snapshot_sha256") != snapshot_sha:
        raise ContractError("frozen dependency snapshot hash differs")
    return value
