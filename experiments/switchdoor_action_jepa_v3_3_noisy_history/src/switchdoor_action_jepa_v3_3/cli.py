from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="SwitchDoor Action-JEPA V3.3")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")
    sub.add_parser("verify-data")

    cache = sub.add_parser("cache-latents")
    cache.add_argument(
        "--factory",
        default="switchdoor_action_jepa_v3_3.encoder:create_vjepa_encoder",
    )
    cache.add_argument("--source-root", required=True)
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--device", required=True)
    cache.add_argument("--batch-size", type=int, default=32)
    cache.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "selection", "confirmation"),
        default=["train", "selection"],
    )
    cache.add_argument("--checkpoint-dir")
    cache.add_argument("--v3-2-checkpoint-dir")

    train = sub.add_parser("train")
    train.add_argument("--device", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--v3-2-checkpoint-dir", required=True)
    train.add_argument("--feature-batch-size", type=int, default=256)

    confirm = sub.add_parser("confirm", aliases=["evaluate"])
    confirm.add_argument("--device", required=True)
    confirm.add_argument("--checkpoint-dir", required=True)
    confirm.add_argument("--v3-2-checkpoint-dir", required=True)
    confirm.add_argument("--output", required=True)

    arguments = parser.parse_args()
    if arguments.command == "generate-data":
        from .data import generate_data

        _print(generate_data(force=arguments.force))
    elif arguments.command == "verify-data":
        from .data import verify_data

        _print(verify_data())
    elif arguments.command == "cache-latents":
        from .encoder import cache_latents

        _print(
            cache_latents(
                factory_spec=arguments.factory,
                source_root=arguments.source_root,
                checkpoint_path=arguments.checkpoint,
                device=arguments.device,
                batch_size=arguments.batch_size,
                splits=arguments.splits,
                checkpoint_dir=arguments.checkpoint_dir,
                v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
            )
        )
    elif arguments.command == "train":
        from .train import train_all

        _print(
            train_all(
                device=arguments.device,
                output_dir=Path(arguments.output_dir),
                v32_checkpoint_dir=Path(arguments.v3_2_checkpoint_dir),
                feature_batch_size=arguments.feature_batch_size,
            )
        )
    else:
        from .evaluate import evaluate

        _print(
            evaluate(
                checkpoint_dir=arguments.checkpoint_dir,
                v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
                device=arguments.device,
                output_path=arguments.output,
            )
        )
