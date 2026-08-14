from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .config import SPLITS
from .data import generate_data, verify_data
from .encoder import cache_latents
from .evaluate import confirm, select_reader
from .train import diagnose_legacy, train_all


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwitchDoor V3.2.1 reader qualification")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")

    verify = commands.add_parser("verify-data")
    verify.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))

    cache = commands.add_parser("cache-latents")
    cache.add_argument(
        "--factory",
        default="switchdoor_action_jepa_v3_2_1.encoder:create_vjepa_encoder",
    )
    cache.add_argument("--source-root", required=True)
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=32)
    cache.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "selection"])
    cache.add_argument("--checkpoint-dir")
    cache.add_argument("--v3-2-checkpoint-dir")
    cache.add_argument("--selection-receipt")

    diagnose = commands.add_parser("diagnose-legacy")
    diagnose.add_argument("--device", default="cuda")
    diagnose.add_argument("--v3-2-checkpoint-dir", required=True)
    diagnose.add_argument("--legacy-v3-2-base", required=True)
    diagnose.add_argument("--output", required=True)

    train = commands.add_parser("train")
    train.add_argument("--device", default="cuda")
    train.add_argument("--v3-2-checkpoint-dir", required=True)
    train.add_argument("--output-dir", required=True)

    select = commands.add_parser("select")
    select.add_argument("--checkpoint-dir", required=True)
    select.add_argument("--device", default="cuda")
    select.add_argument("--output", required=True)

    confirmation = commands.add_parser("confirm")
    confirmation.add_argument("--checkpoint-dir", required=True)
    confirmation.add_argument("--v3-2-checkpoint-dir", required=True)
    confirmation.add_argument("--selection-receipt", required=True)
    confirmation.add_argument("--device", default="cuda")
    confirmation.add_argument("--output", required=True)
    return parser


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "generate-data":
        result = generate_data(force=arguments.force)
    elif arguments.command == "verify-data":
        result = verify_data(splits=tuple(arguments.splits))
    elif arguments.command == "cache-latents":
        result = cache_latents(
            factory_spec=arguments.factory,
            source_root=Path(arguments.source_root),
            checkpoint_path=Path(arguments.checkpoint),
            device=arguments.device,
            batch_size=arguments.batch_size,
            splits=tuple(arguments.splits),
            checkpoint_dir=arguments.checkpoint_dir,
            v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
            selection_receipt=arguments.selection_receipt,
        )
    elif arguments.command == "diagnose-legacy":
        result = diagnose_legacy(
            device=arguments.device,
            output_path=arguments.output,
            v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
            legacy_v32_base=arguments.legacy_v3_2_base,
        )
    elif arguments.command == "train":
        result = train_all(
            device=arguments.device,
            output_dir=arguments.output_dir,
            v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
        )
    elif arguments.command == "select":
        result = select_reader(
            checkpoint_dir=arguments.checkpoint_dir,
            device=arguments.device,
            output_path=arguments.output,
        )
    elif arguments.command == "confirm":
        result = confirm(
            checkpoint_dir=arguments.checkpoint_dir,
            v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
            selection_receipt=arguments.selection_receipt,
            device=arguments.device,
            output_path=arguments.output,
        )
    else:  # pragma: no cover - argparse enforces the branch.
        raise AssertionError(arguments.command)
    _print(result)
    return 0
