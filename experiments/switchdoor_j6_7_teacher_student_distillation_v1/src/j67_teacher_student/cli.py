from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .adapter import load_contracts
from .config import DEFAULT_CONFIG, load_config


def _add_common_run_arguments(parser: argparse.ArgumentParser) -> None:
    method = load_config()
    suite = (
        DEFAULT_CONFIG.parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    ).resolve()
    parser.add_argument("--suite-config", type=Path, default=suite)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SwitchDoor J6.7 utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate-config")
    validate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    validate.add_argument("--with-shared-core", action="store_true")
    describe = sub.add_parser("describe")
    describe.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    train = sub.add_parser("train")
    _add_common_run_arguments(train)
    train.add_argument("--recipe", choices=("teacher", "student"), required=True)
    train.add_argument("--alignment-sources", type=Path, required=True)
    train.add_argument("--seed", type=int, required=True)
    evaluate = sub.add_parser("evaluate")
    _add_common_run_arguments(evaluate)
    evaluate.add_argument("--recipe", choices=("teacher", "student"), required=True)
    evaluate.add_argument("--split", choices=("dev", "confirmation"), required=True)
    evaluate.add_argument("--checkpoint-receipt", type=Path, required=True)
    evaluate.add_argument("--confirmation-authorization", type=Path)
    evaluate.add_argument("--checkpoint-registry", type=Path)
    evaluate.add_argument("--confirmation-registry", type=Path)
    args = parser.parse_args(argv)
    if args.command in {"validate-config", "describe"}:
        config = (
            load_contracts(args.config)[0]
            if getattr(args, "with_shared_core", False)
            else load_config(args.config)
        )
        print(
            json.dumps(
                {
                    "valid": True,
                    "protocol_id": config["protocol_id"],
                    "arms": list(config["arms"]),
                }
            )
        )
        return 0
    from switchdoor_j6_method_core import (
        run_plugin_evaluation,
        run_plugin_training,
    )

    plugin_path = (
        "j67_teacher_student.plugin:build_teacher_plugin"
        if args.recipe == "teacher"
        else "j67_teacher_student.plugin:build_student_plugin"
    )
    if args.command == "train":
        run_plugin_training(
            plugin_path=plugin_path,
            config_path=args.suite_config,
            runtime_path=args.runtime,
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            alignment_sources_path=args.alignment_sources,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    else:
        run_plugin_evaluation(
            plugin_path=plugin_path,
            config_path=args.suite_config,
            runtime_path=args.runtime,
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            split=args.split,
            checkpoint_receipt_path=args.checkpoint_receipt,
            confirmation_authorization_path=args.confirmation_authorization,
            checkpoint_registry_path=args.checkpoint_registry,
            confirmation_registry_path=args.confirmation_registry,
            output_dir=args.output_dir,
        )
    return 0
