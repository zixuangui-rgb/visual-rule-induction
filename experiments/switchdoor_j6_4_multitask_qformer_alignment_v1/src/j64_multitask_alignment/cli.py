from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any

from .config import DEFAULT_CONFIG, PACKAGE_ROOT, config_sha256, load_config
from .core_adapter import shared_core

PLUGIN_PATH = "j64_multitask_alignment.plugin:build_plugin"
DEFAULT_SUITE_CONFIG = (
    PACKAGE_ROOT.parent
    / "_shared"
    / "switchdoor_j6_method_core_v1"
    / "config"
    / "suite.json"
)


def _common_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite-config", default=str(DEFAULT_SUITE_CONFIG))
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--latent-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-j64")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-config")
    validate.add_argument("--config", default=str(DEFAULT_CONFIG))
    commands.add_parser("plugin-info")

    train = commands.add_parser("train")
    _common_run_arguments(train)
    train.add_argument("--alignment-sources", required=True)
    train.add_argument("--seed", required=True, type=int)

    evaluate = commands.add_parser("evaluate")
    _common_run_arguments(evaluate)
    evaluate.add_argument("--split", required=True, choices=("dev", "confirmation"))
    evaluate.add_argument("--checkpoint-receipt", required=True)
    evaluate.add_argument("--confirmation-authorization")
    evaluate.add_argument("--checkpoint-registry")
    evaluate.add_argument("--confirmation-registry")
    return parser


def run(args: argparse.Namespace) -> Mapping[str, Any] | list[Mapping[str, Any]]:
    if args.command == "validate-config":
        config = load_config(args.config)
        return {
            "valid": True,
            "protocol_id": config["protocol_id"],
            "scientific_config_sha256": config_sha256(config),
        }
    if args.command == "plugin-info":
        return {
            "plugin": PLUGIN_PATH,
            "recipe_id": "j64.multitask_qformer",
            "control_recipe_id": "common.global16_reference",
            "control_is_reused_not_retrained": True,
        }
    core = shared_core()
    if args.command == "train":
        return core.run_plugin_training(
            plugin_path=PLUGIN_PATH,
            config_path=args.suite_config,
            runtime_path=args.runtime,
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            alignment_sources_path=args.alignment_sources,
            seed=args.seed,
            output_dir=args.output_dir,
            formal=not args.smoke,
        )
    if args.command == "evaluate":
        return core.run_plugin_evaluation(
            plugin_path=PLUGIN_PATH,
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
            formal=not args.smoke,
        )
    raise AssertionError(args.command)


def main() -> None:
    result = run(build_parser().parse_args())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
