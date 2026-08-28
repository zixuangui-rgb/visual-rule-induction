"""Server-facing audit, freeze, run and score lifecycle."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import load_checkpoint

from .binding import (
    file_sha256,
    freeze_stage3,
    read_json,
    read_jsonl,
    scientific_implementation_sha256,
    validate_freeze,
    write_json,
    write_jsonl,
)
from .capsule import build_decision_capsule, write_decision_capsule
from .config import canonical_sha256, load_config, scientific_config_sha256
from .experiment import run_pair, validate_trajectory_replay
from .scoring import score_stage3
from .topology import audit_stage3_topology, build_run_schedule


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage3")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("audit", help="validate config, roster, D4 and manipulation assay")
    freeze = subparsers.add_parser("freeze", help="bind B artifacts before formal calls")
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--output", required=True)
    run = subparsers.add_parser("run", help="run or deterministically resume all paired blocks")
    run.add_argument("--freeze", required=True)
    run.add_argument("--output", required=True)
    score = subparsers.add_parser("score", help="deep replay, score and export one capsule")
    score.add_argument("--freeze", required=True)
    score.add_argument("--output", required=True)
    return parser


def _require_output_parent(freeze_path: Path, output: Path) -> None:
    if freeze_path.resolve().parent != output.resolve():
        raise ContractError("run/score output must be the directory containing the freeze")


@contextmanager
def _exclusive_lock(output: Path) -> Any:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".stage3.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError("another Stage 3 process holds the output lock") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _lease(freeze_path: Path, freeze: Mapping[str, Any], output: Path) -> dict[str, Any]:
    runtime = freeze["runtime"]
    path = Path(str(runtime["confirmation_lease_path"]))
    expected = {
        "schema": "switchdoor-stage3-confirmation-lease-v1",
        "scientific_binding_id": freeze["scientific_binding_id"],
        "run_nonce": runtime["run_nonce"],
        "freeze_sha256": file_sha256(freeze_path),
        "output_directory": str(output.resolve()),
    }
    if path.exists():
        value = read_json(path)
        if (
            set(value) != {*expected, "claimed_at_utc"}
            or any(value.get(key) != item for key, item in expected.items())
            or not isinstance(value.get("claimed_at_utc"), str)
        ):
            raise ContractError("run nonce is already leased to another binding or output")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {**expected, "claimed_at_utc": datetime.now(UTC).isoformat()}
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return _lease(freeze_path, freeze, output)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return value


def _predictors(freeze: Mapping[str, Any]) -> tuple[dict[int, Any], dict[int, str]]:
    predictors: dict[int, Any] = {}
    hashes: dict[int, str] = {}
    for seed in (0, 1, 2):
        binding = freeze["runtime"]["conditioned_predictors"][str(seed)]
        loaded = load_checkpoint(binding["path"], expected_sha256=binding["sha256"])
        if loaded.model.training:
            raise ContractError("formal predictor must remain in eval mode")
        if any(parameter.requires_grad for parameter in loaded.model.parameters()):
            # The checkpoint loader does not disable gradients, but formal inference must.
            loaded.model.requires_grad_(False)
        predictors[seed] = loaded.model
        hashes[seed] = binding["sha256"]
    return predictors, hashes


def _block_path(output: Path, block_id: str) -> Path:
    return output / "blocks" / f"{block_id}.json"


def _reject_terminal_rerun(output: Path) -> None:
    terminal_names = (
        "stage3_score.json",
        "stage3_essential_artifact_manifest.json",
        str(load_config()["capsule"]["filename"]),
    )
    if any((output / name).exists() for name in terminal_names):
        raise ContractError("formal run cannot resume after terminal scoring artifacts exist")


def _validate_execution_receipt(
    receipt: Mapping[str, Any],
    *,
    freeze: Mapping[str, Any],
    lease: Mapping[str, Any],
    trajectories_path: Path,
) -> None:
    fields = {
        "schema",
        "status",
        "scientific_binding_id",
        "run_nonce",
        "lease_sha256",
        "run_blocks",
        "trajectory_rows",
        "level_rows",
        "trajectories_sha256",
        "resumed_existing_blocks",
        "optimizer_updates",
        "completed_at_utc",
    }
    resumed = receipt.get("resumed_existing_blocks")
    completed_at = receipt.get("completed_at_utc")
    if set(receipt) != fields:
        raise ContractError("execution receipt has missing or extra fields")
    try:
        parsed_completed_at = datetime.fromisoformat(str(completed_at))
    except ValueError as error:
        raise ContractError("execution receipt completion time is malformed") from error
    if (
        receipt.get("schema") != "switchdoor-stage3-execution-receipt-v1"
        or receipt.get("status") != "STAGE3_EXECUTION_COMPLETE"
        or receipt.get("scientific_binding_id") != freeze["scientific_binding_id"]
        or receipt.get("run_nonce") != freeze["runtime"]["run_nonce"]
        or receipt.get("lease_sha256") != canonical_sha256(lease)
        or receipt.get("run_blocks") != 192
        or receipt.get("trajectory_rows") != 384
        or receipt.get("level_rows") != 1152
        or receipt.get("trajectories_sha256") != file_sha256(trajectories_path)
        or isinstance(resumed, bool)
        or not isinstance(resumed, int)
        or not 0 <= resumed <= 192
        or receipt.get("optimizer_updates") != 0
        or not isinstance(completed_at, str)
        or parsed_completed_at.tzinfo is None
    ):
        raise ContractError("execution receipt differs from complete formal artifacts")


def _validate_block_file(
    path: Path,
    *,
    block: Any,
    predictor: Any,
    checkpoint_sha256: str,
    binding_id: str,
) -> list[dict[str, Any]]:
    value = read_json(path)
    if set(value) != {"schema", "block", "rows"} or value.get("schema") != (
        "switchdoor-stage3-block-v1"
    ):
        raise ContractError("block artifact schema changed")
    if value.get("block") != block.to_dict():
        raise ContractError("block artifact differs from the frozen schedule")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != 2:
        raise ContractError("block artifact must contain two arm rows")
    expected_order = [
        (block.arm_order[0], 1),
        (block.arm_order[1], 2),
    ]
    observed_order = [
        (row.get("arm"), row.get("execution_order_index"))
        for row in rows
        if isinstance(row, Mapping)
    ]
    if observed_order != expected_order:
        raise ContractError("block artifact arm rows differ from the frozen order")
    for row in rows:
        validate_trajectory_replay(
            row,
            predictor=predictor,
            expected_binding_id=binding_id,
            expected_checkpoint_sha256=checkpoint_sha256,
        )
    return rows


def run_confirmation(freeze_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    freeze_source = Path(freeze_path).resolve()
    output = Path(output_dir).resolve()
    _require_output_parent(freeze_source, output)
    with _exclusive_lock(output):
        _reject_terminal_rerun(output)
        freeze = validate_freeze(freeze_source)
        lease = _lease(freeze_source, freeze, output)
        predictors, hashes = _predictors(freeze)
        rows: list[dict[str, Any]] = []
        resumed = 0
        for block in build_run_schedule():
            path = _block_path(output, block.block_id)
            if path.exists():
                block_rows = _validate_block_file(
                    path,
                    block=block,
                    predictor=predictors[block.model_seed],
                    checkpoint_sha256=hashes[block.model_seed],
                    binding_id=freeze["scientific_binding_id"],
                )
                resumed += 1
            else:
                block_rows = list(
                    run_pair(
                        scientific_binding_id=freeze["scientific_binding_id"],
                        block=block,
                        predictor=predictors[block.model_seed],
                        predictor_checkpoint_sha256=hashes[block.model_seed],
                    )
                )
                write_json(
                    path,
                    {
                        "schema": "switchdoor-stage3-block-v1",
                        "block": block.to_dict(),
                        "rows": block_rows,
                    },
                )
            rows.extend(block_rows)
        trajectories_path = output / "stage3_trajectories.jsonl"
        write_jsonl(trajectories_path, rows)
        receipt_path = output / "stage3_execution_receipt.json"
        if receipt_path.exists():
            receipt = read_json(receipt_path)
        else:
            receipt = {
                "schema": "switchdoor-stage3-execution-receipt-v1",
                "status": "STAGE3_EXECUTION_COMPLETE",
                "scientific_binding_id": freeze["scientific_binding_id"],
                "run_nonce": freeze["runtime"]["run_nonce"],
                "lease_sha256": canonical_sha256(lease),
                "run_blocks": len(build_run_schedule()),
                "trajectory_rows": len(rows),
                "level_rows": sum(len(row["levels"]) for row in rows),
                "trajectories_sha256": file_sha256(trajectories_path),
                "resumed_existing_blocks": resumed,
                "optimizer_updates": 0,
                "completed_at_utc": datetime.now(UTC).isoformat(),
            }
            write_json(receipt_path, receipt)
        _validate_execution_receipt(
            receipt,
            freeze=freeze,
            lease=lease,
            trajectories_path=trajectories_path,
        )
        return receipt


def score_confirmation(freeze_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    freeze_source = Path(freeze_path).resolve()
    output = Path(output_dir).resolve()
    _require_output_parent(freeze_source, output)
    with _exclusive_lock(output):
        freeze = validate_freeze(freeze_source)
        lease = _lease(freeze_source, freeze, output)
        receipt_path = output / "stage3_execution_receipt.json"
        receipt = read_json(receipt_path)
        trajectories_path = output / "stage3_trajectories.jsonl"
        rows = read_jsonl(trajectories_path)
        _validate_execution_receipt(
            receipt,
            freeze=freeze,
            lease=lease,
            trajectories_path=trajectories_path,
        )
        predictors, hashes = _predictors(freeze)
        score = score_stage3(
            rows,
            predictors=predictors,
            checkpoint_sha256_by_seed=hashes,
            scientific_binding_id=freeze["scientific_binding_id"],
            root_manifest_sha256=freeze["binding_payload"]["root_manifest_sha256"],
            optimizer_updates=int(receipt["optimizer_updates"]),
        )
        score_path = output / "stage3_score.json"
        write_json(score_path, score)
        essential = {
            "schema": "switchdoor-stage3-essential-artifact-manifest-v1",
            "scientific_binding_id": freeze["scientific_binding_id"],
            "files": {
                name: file_sha256(path)
                for name, path in (
                    ("freeze", freeze_source),
                    ("root_manifest", output / "stage3_root_manifest.jsonl"),
                    ("trajectories", trajectories_path),
                    ("execution_receipt", receipt_path),
                    ("score", score_path),
                )
            },
        }
        essential_path = output / "stage3_essential_artifact_manifest.json"
        write_json(essential_path, essential)
        capsule = build_decision_capsule(
            freeze,
            score,
            execution_receipt_sha256=file_sha256(receipt_path),
            essential_artifact_manifest_sha256=file_sha256(essential_path),
        )
        capsule_path = output / load_config()["capsule"]["filename"]
        capsule_sha256 = write_decision_capsule(capsule_path, capsule)
        return {
            "status": score["status"],
            "scientific_binding_id": freeze["scientific_binding_id"],
            "score_sha256": file_sha256(score_path),
            "capsule_sha256": capsule_sha256,
            "capsule_bytes": capsule_path.stat().st_size,
            "decision": score["decision"],
        }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "audit":
        _emit(
            {
                **audit_stage3_topology(),
                "scientific_config_sha256": scientific_config_sha256(),
                "scientific_implementation_sha256": scientific_implementation_sha256(),
            }
        )
        return 0
    if args.command == "freeze":
        freeze = freeze_stage3(args.runtime, args.output)
        _emit(
            {
                "status": freeze["status"],
                "scientific_binding_id": freeze["scientific_binding_id"],
            }
        )
        return 0
    if args.command == "run":
        _emit(run_confirmation(args.freeze, args.output))
        return 0
    if args.command == "score":
        _emit(score_confirmation(args.freeze, args.output))
        return 0
    raise AssertionError("unreachable command")


__all__ = ["main", "run_confirmation", "score_confirmation"]
