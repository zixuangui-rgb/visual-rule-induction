"""Command-line entry points for the reference Stage 4 workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .audit import audit_design
from .config import SPLITS
from .contracts import ContractError, canonical_json_bytes
from .data import prepare_split
from .encoder import cache_latents
from .evaluation import evaluate_split
from .freeze import create_freeze_receipt, file_sha256
from .scoring import score_results
from .training import run_reserved_smoke, train_all


def _runtime(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read runtime config: {source}") from exc
    required = {
        "device",
        "encoder_batch_size",
        "vjepa_source_root",
        "vjepa_checkpoint_path",
        "encoder_factory",
    }
    if not isinstance(value, dict) or not required <= set(value):
        raise ContractError(f"runtime config must contain {sorted(required)}")
    if isinstance(value["encoder_batch_size"], bool) or int(value["encoder_batch_size"]) <= 0:
        raise ContractError("encoder_batch_size must be positive")
    return value


def _emit(value: Any) -> None:
    print(canonical_json_bytes(value).decode("utf-8"))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="switchdoor-stage4")
    commands = root.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit-design")
    audit.add_argument("--full-cubes", action="store_true")

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--split", choices=SPLITS, required=True)
    prepare.add_argument("--artifact-root", required=True)
    prepare.add_argument("--freeze-receipt")

    cache = commands.add_parser("cache-latents")
    cache.add_argument("--split", choices=SPLITS, required=True)
    cache.add_argument("--artifact-root", required=True)
    cache.add_argument("--runtime", required=True)
    cache.add_argument("--freeze-receipt")

    train = commands.add_parser("train")
    train.add_argument("--artifact-root", required=True)
    train.add_argument("--runtime", required=True)

    smoke = commands.add_parser("smoke")
    smoke.add_argument("--artifact-root", required=True)
    smoke.add_argument("--runtime", required=True)

    freeze = commands.add_parser("freeze")
    freeze.add_argument("--artifact-root", required=True)
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--output", required=True)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--split", choices=("validation", "confirmation"), required=True)
    evaluate.add_argument("--artifact-root", required=True)
    evaluate.add_argument("--runtime", required=True)
    evaluate.add_argument("--freeze-receipt")

    score = commands.add_parser("score")
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--freeze-receipt", required=True)
    score.add_argument("--deviation", action="append", default=[])
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "audit-design":
        _emit(audit_design(full_cubes=bool(args.full_cubes)))
    elif args.command == "prepare":
        _emit(
            prepare_split(
                args.split,
                args.artifact_root,
                confirmation_receipt=args.freeze_receipt,
            )
        )
    elif args.command == "cache-latents":
        runtime = _runtime(args.runtime)
        _emit(
            cache_latents(
                args.split,
                args.artifact_root,
                factory_spec=str(runtime["encoder_factory"]),
                source_root=str(runtime["vjepa_source_root"]),
                checkpoint_path=str(runtime["vjepa_checkpoint_path"]),
                device=str(runtime["device"]),
                batch_size=int(runtime["encoder_batch_size"]),
                confirmation_receipt=args.freeze_receipt,
            )
        )
    elif args.command == "train":
        runtime = _runtime(args.runtime)
        _emit(train_all(args.artifact_root, device=str(runtime["device"])))
    elif args.command == "smoke":
        runtime = _runtime(args.runtime)
        _emit(run_reserved_smoke(args.artifact_root, device=str(runtime["device"])))
    elif args.command == "freeze":
        runtime = _runtime(args.runtime)
        _emit(
            create_freeze_receipt(
                args.artifact_root,
                args.output,
                runtime_record=runtime,
            )
        )
    elif args.command == "evaluate":
        runtime = _runtime(args.runtime)
        _emit(
            evaluate_split(
                args.split,
                args.artifact_root,
                device=str(runtime["device"]),
                freeze_receipt=args.freeze_receipt,
            )
        )
    elif args.command == "score":
        capsule = score_results(
            args.input,
            args.output,
            freeze_receipt=args.freeze_receipt,
            deviations=list(args.deviation),
        )
        _emit(
            {
                "logical_output": Path(args.output).name,
                "sha256": file_sha256(args.output),
                "result_state": capsule["result_state"],
            }
        )
    else:  # pragma: no cover
        raise ContractError(f"unknown command: {args.command}")
    return 0


__all__ = ["main", "parser"]
