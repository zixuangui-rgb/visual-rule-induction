from __future__ import annotations

import argparse
import json
from typing import Any

from .config import SPLITS
from .data import generate_data, verify_data
from .encoder import cache_latents
from .evaluate import evaluate
from .train import train_all


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwitchDoor Action-JEPA v3 history goal")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")
    commands.add_parser("verify-data")
    cache = commands.add_parser("cache-latents")
    cache.add_argument(
        "--factory", default="switchdoor_action_jepa_v3.encoder:create_vjepa_encoder"
    )
    cache.add_argument("--source-root", required=True)
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--device", required=True)
    cache.add_argument("--batch-size", required=True, type=int)
    cache.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "selection"])
    cache.add_argument("--checkpoint-dir")
    train = commands.add_parser("train")
    train.add_argument("--device", required=True)
    train.add_argument("--output-dir", required=True)
    confirm = commands.add_parser("confirm")
    confirm.add_argument("--checkpoint-dir", required=True)
    confirm.add_argument("--device", required=True)
    confirm.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "generate-data":
        _print(generate_data(force=args.force))
    elif args.command == "verify-data":
        _print(verify_data())
    elif args.command == "cache-latents":
        _print(
            cache_latents(
                factory_spec=args.factory,
                source_root=args.source_root,
                checkpoint_path=args.checkpoint,
                device=args.device,
                batch_size=args.batch_size,
                splits=args.splits,
                checkpoint_dir=args.checkpoint_dir,
            )
        )
    elif args.command == "train":
        _print(train_all(device=args.device, output_dir=args.output_dir))
    elif args.command == "confirm":
        _print(
            evaluate(
                checkpoint_dir=args.checkpoint_dir,
                device=args.device,
                output_path=args.output,
            )["summary"]
        )


if __name__ == "__main__":
    main()
