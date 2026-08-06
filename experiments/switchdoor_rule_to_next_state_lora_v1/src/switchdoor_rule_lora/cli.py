from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .common import ContractError
from .config import load_config
from .data import audit, prepare
from .hf_backend import run_reference, train_reference
from .scoring import (
    compare_confirmation,
    mock_responses,
    score_files,
    select_checkpoint,
)


def _pairs(values: Sequence[str], *, key_type: type = str) -> dict[Any, str]:
    result: dict[Any, str] = {}
    for value in values:
        if "=" not in value:
            raise ContractError(f"expected KEY=PATH, got {value!r}")
        key, path = value.split("=", 1)
        converted = key_type(key)
        if converted in result:
            raise ContractError(f"duplicate mapping key: {converted}")
        result[converted] = path
    return result


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-rule-lora",
        description="SwitchDoor direction-B LoRA qualification",
    )
    parser.add_argument("--config", default=None, help="experiment.json or package root")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("validate-config")

    command = commands.add_parser("prepare")
    command.add_argument("--output-dir", required=True)

    command = commands.add_parser("audit-data")
    command.add_argument("--data-dir", required=True)

    command = commands.add_parser("train-reference")
    command.add_argument("--data", required=True)
    command.add_argument("--output-dir", required=True)
    command.add_argument("--runtime", required=True)
    command.add_argument("--mode", choices=("tuning", "final"), required=True)
    command.add_argument("--seed", type=int, required=True)
    command.add_argument("--epochs", type=int, required=True)

    command = commands.add_parser("run-reference")
    command.add_argument("--requests", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--runtime", required=True)
    command.add_argument("--condition-id", required=True)
    command.add_argument("--adapter", default=None)
    command.add_argument("--adapter-meta", default=None)
    command.add_argument("--adapter-epoch", type=int, default=None)

    command = commands.add_parser("mock-responses")
    command.add_argument("--requests", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--mode", choices=("perfect", "constant", "invalid"), required=True)
    command.add_argument("--condition-id", required=True)
    command.add_argument("--adapter", default=None)
    command.add_argument("--adapter-mode", choices=("tuning", "final"), default=None)
    command.add_argument("--training-seed", type=int, default=None)
    command.add_argument("--adapter-epoch", type=int, default=None)

    command = commands.add_parser("score-file")
    command.add_argument("--requests", required=True)
    command.add_argument("--responses", required=True)
    command.add_argument("--output", required=True)
    adapter = command.add_mutually_exclusive_group()
    adapter.add_argument("--expect-adapter", action="store_true")
    adapter.add_argument("--expect-no-adapter", action="store_true")
    command.add_argument(
        "--allow-mock",
        action="store_true",
        help="diagnostic only; formal scoring refuses mock artifacts",
    )

    command = commands.add_parser("select-checkpoint")
    command.add_argument("--requests", required=True)
    command.add_argument(
        "--epoch-response",
        action="append",
        required=True,
        metavar="EPOCH=PATH",
    )
    command.add_argument("--output", required=True)
    command.add_argument(
        "--allow-mock",
        action="store_true",
        help="diagnostic only; resulting selection is marked mock",
    )

    command = commands.add_parser("score-confirmation")
    command.add_argument("--development-requests", required=True)
    command.add_argument(
        "--tuning-response",
        action="append",
        required=True,
        metavar="EPOCH=PATH",
    )
    command.add_argument("--requests", required=True)
    command.add_argument("--base-responses", required=True)
    command.add_argument("--seen-requests", required=True)
    command.add_argument("--base-seen-responses", required=True)
    command.add_argument(
        "--lora-response",
        action="append",
        required=True,
        metavar="TRAINING_SEED=PATH",
    )
    command.add_argument(
        "--lora-seen-response",
        action="append",
        required=True,
        metavar="TRAINING_SEED=PATH",
    )
    command.add_argument("--selection", required=True)
    command.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config_path = args.config
    if args.command == "validate-config":
        config = load_config(config_path)
        _print({"protocol_id": config["protocol_id"], "validation": "PASS"})
    elif args.command == "prepare":
        _print(prepare(args.output_dir, config_path=config_path))
    elif args.command == "audit-data":
        _print(audit(args.data_dir, config_path=config_path))
    elif args.command == "train-reference":
        _print(
            train_reference(
                args.data,
                args.output_dir,
                args.runtime,
                mode=args.mode,
                seed=args.seed,
                epochs=args.epochs,
                config_path=config_path,
            )
        )
    elif args.command == "run-reference":
        _print(
            run_reference(
                args.requests,
                args.output,
                args.runtime,
                adapter_path=args.adapter,
                adapter_meta_path=args.adapter_meta,
                adapter_epoch=args.adapter_epoch,
                condition_id=args.condition_id,
                config_path=config_path,
            )
        )
    elif args.command == "mock-responses":
        _print(
            mock_responses(
                args.requests,
                args.output,
                mode=args.mode,
                condition_id=args.condition_id,
                adapter_path=args.adapter,
                adapter_mode=args.adapter_mode,
                training_seed=args.training_seed,
                adapter_epoch=args.adapter_epoch,
                config_path=config_path,
            )
        )
    elif args.command == "score-file":
        expect_adapter = True if args.expect_adapter else False if args.expect_no_adapter else None
        result = score_files(
            args.requests,
            args.responses,
            args.output,
            config_path=config_path,
            expect_adapter=expect_adapter,
            allow_mock=args.allow_mock,
        )
        _print(
            {
                key: value
                for key, value in result.items()
                if key not in {"records", "edge_records", "cell_records"}
            }
        )
    elif args.command == "select-checkpoint":
        _print(
            select_checkpoint(
                args.requests,
                _pairs(args.epoch_response, key_type=int),
                args.output,
                config_path=config_path,
                allow_mock=args.allow_mock,
            )
        )
    elif args.command == "score-confirmation":
        _print(
            compare_confirmation(
                args.development_requests,
                _pairs(args.tuning_response, key_type=int),
                args.requests,
                args.base_responses,
                _pairs(args.lora_response, key_type=int),
                args.seen_requests,
                args.base_seen_responses,
                _pairs(args.lora_seen_response, key_type=int),
                args.selection,
                args.output_dir,
                config_path=config_path,
            )
        )
    else:  # pragma: no cover
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
