from __future__ import annotations

import argparse
import json
from typing import Any

from .alignment import derive_alignment_sources_from_j62
from .contract import load_suite_config
from .errors import ContractError
from .initialization import make_initialization_receipt
from .io import read_jsonl
from .plugin import run_plugin_evaluation, run_plugin_training
from .registry import (
    CONFIRMATION_PANEL_STATUSES,
    authorize_confirmation,
    freeze_checkpoint_registry,
    validate_confirmation_registry,
)
from .scoring import aggregate_suite_confirmation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-j6-core")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    validate.add_argument("--config", required=True)

    derive = subparsers.add_parser("derive-alignment")
    derive.add_argument("--config", required=True)
    derive.add_argument("--data-dir", required=True)
    derive.add_argument("--latent-dir", required=True)
    derive.add_argument("--output", required=True)
    derive.add_argument(
        "--splits", nargs="+", choices=("train", "dev"), default=["train", "dev"]
    )
    derive.add_argument("--smoke", action="store_true")

    initialization = subparsers.add_parser("make-init-receipt")
    initialization.add_argument("--config", required=True)
    initialization.add_argument(
        "--kind",
        required=True,
        choices=("global16_raw", "direct49_raw", "rank16_lora_raw"),
    )
    initialization.add_argument("--seed", required=True, type=int)
    initialization.add_argument("--artifact", required=True)
    initialization.add_argument("--output", required=True)

    materialize = subparsers.add_parser("materialize-reference-init")
    materialize.add_argument("--config", required=True)
    materialize.add_argument("--runtime", required=True)
    materialize.add_argument("--seed", required=True, type=int)
    materialize.add_argument("--output-dir", required=True)

    student_runtime = subparsers.add_parser("bind-student-runtime")
    student_runtime.add_argument("--runtime", required=True)
    student_runtime.add_argument("--teacher-receipt", required=True)
    student_runtime.add_argument("--seed", required=True, type=int)
    student_runtime.add_argument("--output", required=True)

    train = subparsers.add_parser("train-plugin")
    _common_plugin_arguments(train)
    train.add_argument("--alignment-sources", required=True)
    train.add_argument("--seed", required=True, type=int)

    evaluate = subparsers.add_parser("evaluate-plugin")
    _common_plugin_arguments(evaluate)
    evaluate.add_argument("--split", required=True, choices=("dev", "confirmation"))
    evaluate.add_argument("--checkpoint-receipt", required=True)
    evaluate.add_argument("--confirmation-authorization")
    evaluate.add_argument("--checkpoint-registry")
    evaluate.add_argument("--confirmation-registry")

    freeze = subparsers.add_parser("freeze-suite")
    freeze.add_argument("--config", required=True)
    receipt_source = freeze.add_mutually_exclusive_group(required=True)
    receipt_source.add_argument("--receipts")
    receipt_source.add_argument("--receipt-files", nargs="+")
    freeze.add_argument("--output", required=True)

    panel = subparsers.add_parser("make-confirmation-registry")
    panel.add_argument("--config", required=True)
    panel.add_argument("--data-dir", required=True)
    panel.add_argument("--latent-dir", required=True)
    panel.add_argument(
        "--panel-status", required=True, choices=CONFIRMATION_PANEL_STATUSES
    )
    panel.add_argument("--output", required=True)

    authorize = subparsers.add_parser("authorize-confirmation")
    authorize.add_argument("--config", required=True)
    authorize.add_argument("--checkpoint-registry", required=True)
    authorize.add_argument("--confirmation-registry", required=True)
    authorize.add_argument("--output", required=True)

    aggregate = subparsers.add_parser("aggregate-suite")
    aggregate.add_argument("--config", required=True)
    aggregate.add_argument("--checkpoint-registry", required=True)
    aggregate.add_argument("--confirmation-registry", required=True)
    aggregate.add_argument("--confirmation-authorization", required=True)
    report_source = aggregate.add_mutually_exclusive_group(required=True)
    report_source.add_argument("--reports-manifest")
    report_source.add_argument("--report-files", nargs="+")
    aggregate.add_argument("--output", required=True)
    return parser


def _common_plugin_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--latent-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true")


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    result: Any
    if arguments.command == "validate-config":
        config = load_suite_config(arguments.config)
        result = {"protocol_id": config["protocol_id"], "valid": True}
    elif arguments.command == "derive-alignment":
        config = load_suite_config(arguments.config)
        result = derive_alignment_sources_from_j62(
            arguments.data_dir,
            arguments.output,
            config,
            latent_dir=arguments.latent_dir,
            splits=arguments.splits,
            formal=not arguments.smoke,
        )
    elif arguments.command == "make-init-receipt":
        from .io import write_json

        config = load_suite_config(arguments.config)
        if arguments.seed not in config["training"]["training_seeds"]:
            raise ContractError("initialization seed is not registered")
        result = make_initialization_receipt(
            arguments.artifact,
            kind=arguments.kind,
            training_seed=arguments.seed,
        )
        write_json(arguments.output, result)
    elif arguments.command == "materialize-reference-init":
        from .reference_initialization import materialize_reference_initializations

        result = materialize_reference_initializations(
            config_path=arguments.config,
            runtime_path=arguments.runtime,
            seed=arguments.seed,
            output_dir=arguments.output_dir,
        )
    elif arguments.command == "bind-student-runtime":
        from .reference_initialization import bind_student_teacher_runtime

        result = bind_student_teacher_runtime(
            runtime_path=arguments.runtime,
            teacher_receipt_path=arguments.teacher_receipt,
            seed=arguments.seed,
            output_path=arguments.output,
        )
    elif arguments.command == "train-plugin":
        result = run_plugin_training(
            plugin_path=arguments.plugin,
            config_path=arguments.config,
            runtime_path=arguments.runtime,
            data_dir=arguments.data_dir,
            latent_dir=arguments.latent_dir,
            alignment_sources_path=arguments.alignment_sources,
            seed=arguments.seed,
            output_dir=arguments.output_dir,
            formal=not arguments.smoke,
        )
    elif arguments.command == "evaluate-plugin":
        result = run_plugin_evaluation(
            plugin_path=arguments.plugin,
            config_path=arguments.config,
            runtime_path=arguments.runtime,
            data_dir=arguments.data_dir,
            latent_dir=arguments.latent_dir,
            split=arguments.split,
            checkpoint_receipt_path=arguments.checkpoint_receipt,
            confirmation_authorization_path=arguments.confirmation_authorization,
            checkpoint_registry_path=arguments.checkpoint_registry,
            confirmation_registry_path=arguments.confirmation_registry,
            output_dir=arguments.output_dir,
            formal=not arguments.smoke,
        )
    elif arguments.command == "freeze-suite":
        from .io import read_json

        config = load_suite_config(arguments.config)
        records = (
            read_jsonl(arguments.receipts)
            if arguments.receipts is not None
            else [read_json(path) for path in arguments.receipt_files]
        )
        result = freeze_checkpoint_registry(
            records, config, destination=arguments.output
        )
    elif arguments.command == "make-confirmation-registry":
        from .adapters import derive_confirmation_panel_registry_inputs
        from .registry import make_confirmation_registry

        config = load_suite_config(arguments.config)
        panel = derive_confirmation_panel_registry_inputs(
            arguments.data_dir,
            arguments.latent_dir,
            config,
            formal=True,
        )
        result = make_confirmation_registry(
            panel_id=panel["panel_id"],
            panel_status=arguments.panel_status,
            data_identity=panel["data_identity"],
            root_ids_by_stratum=panel["root_ids_by_stratum"],
            config=config,
            destination=arguments.output,
        )
    elif arguments.command == "authorize-confirmation":
        config = load_suite_config(arguments.config)
        validate_confirmation_registry(arguments.confirmation_registry, config)
        result = authorize_confirmation(
            arguments.checkpoint_registry,
            arguments.confirmation_registry,
            config,
            destination=arguments.output,
        )
    elif arguments.command == "aggregate-suite":
        from .io import read_json, write_json

        config = load_suite_config(arguments.config)
        if arguments.reports_manifest is not None:
            manifest = read_json(arguments.reports_manifest)
            if not isinstance(manifest, dict):
                raise TypeError(
                    "reports manifest must map recipe IDs to three report paths"
                )
            reports = {
                recipe: [read_json(path) for path in paths]
                for recipe, paths in manifest.items()
            }
        else:
            reports = {}
            for path in arguments.report_files:
                report = read_json(path)
                recipe = report.get("recipe_id")
                if not isinstance(recipe, str):
                    raise ContractError("one report file lacks recipe_id")
                reports.setdefault(recipe, []).append(report)
        result = aggregate_suite_confirmation(
            reports,
            config=config,
            checkpoint_registry=arguments.checkpoint_registry,
            confirmation_registry=arguments.confirmation_registry,
            confirmation_authorization=arguments.confirmation_authorization,
        )
        write_json(arguments.output, result)
    else:  # pragma: no cover - argparse enforces command choices
        raise AssertionError(arguments.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
